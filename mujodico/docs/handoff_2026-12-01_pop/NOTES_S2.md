# S2 log: batched transfer rollouts + vectorized static grasp checks (2026-12-02)

Files (new, S2-owned): scripts/auto/batch_xfer.py (API), test_s2_static.py, test_s2_transfer.py (serial vs batched),
s2_record.py (runs auto_e2e.main unchanged under timers / cProfile and records every transfer() input and static check;
outputs in results/s2, NOT bench.jsonl), s2_probe.py (rollout timing). Logs: logs/s2/.

## Where the time goes (measured)
- sim_true = MJX true law (jit(scan(true_step)), SAP), on the JAX CPU device. In the pipeline JAX is CPU-only
  (xfer_tool sets JAX_PLATFORMS=cpu). One rollout after compile: cube (H 50) 0.01 s, pen / screwdriver (H 150)
  0.06-0.07 s. First call per seed (IppasLiftedMultipleShooting build + jit) 10-16 s; the dt/2 judge compiles again.
- vmap of the true step over a batch on CPU (B=8): no gain (0.61 s vs 8 x 0.07 s), finals equal to 1e-11.
  => the rollouts themselves are ~1% of transfer; batching them on a GPU cannot give the 3x.
- static_grasp: ~0.35 s per call, all inside Opti.solve (IPOPT); building the NLP is only ~15% of it.
- Full per-seed timers (s2_record.py, auto_e2e.main unchanged, 8 cores, CPU node):
  | seed | wall | abstract NLP | transfer (5 plans) | of which IK | sim_true (incl. init + compile) | static |
  |---|---|---|---|---|---|---|
  | pen s3 | 384 s | 152 s | 151 s | 113 s (75 IK solves, 1.5 s each) | 38 s (20 calls) | 0.3 s (1 call) |
  | screwdriver s10 | 406 s | 148 s | 181 s | 141 s | 40 s (36 calls) | 0.2 s |
  | cube s40 | 409 s | 312 s | 32 s (4 plans) | 6 s | 25 s (48 calls; ~20 s init/compile) | 8.5 s (23 calls) |
  | cube s41 | 79 s | - | - | - | - | 22 s (64 calls, all 32 candidates rejected) |
  => transfer cost = IK (scipy least_squares, finite-difference Jacobian; plan.IK.set converts the object rotation
  matrix to a quaternion in every residual call: 31 s of 113 s) + the judge's per-process build/compile.
- Side finding for the integrator / S1 (not S2's file): in AbstractModel.solve, tag() calls opti.ng twice per constraint
  group; Opti.ng costs ~9 ms here and is called 4616 times on pen s3 = 41 s of the 150 s "NLP" time (quadratic in the
  number of constraints). A local row counter (numel of the constraint expression) would remove it.
- Current shared code vs stored results: pen s3 now gives finals 3.9-7.8 / NaN on all 5 plans (W4E stored 0.0028), cube
  s41 rejects all 32 candidates statically (ILV3: 3 tried). Shared files were edited at 08:57-08:59; not investigated.

## What batch_xfer.py does (all exact, verified)
1. Static checks: StaticChecker caches the Opti per assignment pattern (region normals / ncos as parameters) -> only
   1.2x (IPOPT dominates); SeedPool / StaticPool = fork pool of checkers, candidate_static() = the serial decision rule
   with a look-ahead of `workers` candidates (primary + fallback both prefetched).
   test_s2_static.py, all 32 scored candidates x (ncos 0.7, -1) = 64 checks per seed:
   | task seed | accepts (primary/fallback) | decisions vs serial | max |diff| of returned grasp | serial | pool (8) | speedup |
   |---|---|---|---|---|---|---|
   | cube s40 | 1 / 1 | identical | 0.0 | 22.9 s | 3.0 s | 7.6x |
   | pen s0 | 16 / 31 | identical | 0.0 | 16.7 s | 2.9 s | 5.7x |
   | screwdriver s0 | 13 / 30 | identical | 0.0 | 17.8 s | 4.7 s | 3.8x |
   The decision sequence (primary, fallback, seen_free) from candidate_static() equals the serial one on all three.
   Rejected: CasADi expand=True (SX): 2x faster per check but not exact (1 decision flip on cube s40, grasp diffs ~1).
2. FastIK: plan.IK.solve with the same arithmetic (quaternion once per solve, slot cores once per geom, static env
   frames once per solve): bitwise the same X / errors, 2.1-4.3x faster (pen plan: 16.7 -> 7.7 s; screwdriver 4.3 -> 2.0 s).
3. sim_true_light: the judge without building IppasLiftedMultipleShooting (only the transcription whose true_step the
   judge uses; the same jitted scan) -> bitwise the same states at dt and dt/2 on every recorded control (max diff 0.0).
   Cold start per process (warm XLA disk cache): cube 4.3 + 1.9 s vs 7.6 + 4.8 s (dt + dt/2), pen 6.4 + 3.9 s vs 11.6 + 8.5 s.
4. transfer_batch(pool, ...): auto_e2e.transfer for all plans of a seed; IK of every plan (and of each final-position
   correction pass, lockstep) in the pool's workers with FastIK; rollouts serial in the parent with sim_true_light.
5. rollout_batch / rollout_plan_batch (vmap over control sequences): NOT exact and not faster on CPU. Single rollouts
   1e-14..2e-7 on the final state, but through the ILC / FPOS loop the differences grow to 3e-5..1.5e-4 on finals
   (cube s40 plan 4: 0.097645 vs 0.097672) -> fails the <= 1e-6 gate; on CPU B=8 vmap takes as long as 8 serial calls.
   The GPU is not used: the pipeline's JAX is CPU-only and the rollouts are ~1% of the transfer cost.

## Equivalence + timing, recorded plans (test_s2_transfer.py; warm judge, 8 workers)
| seed | plans | serial transfer | transfer_batch | speedup | us / outs |
|---|---|---|---|---|---|
| cube s40 | 4 | 5.6 s | 1.7 s | 3.3x | identical (max |du| 0.0) |
| pen s3 | 5 | 82.8 s | 11.5 s | 7.2x | identical (0.0; NaN finals equal) |
| screwdriver s10 | 5 | 105.1 s | 25.1 s | 4.2x | identical (0.0) |
(serial transfer in this test is warm: the judge was compiled before; the per-seed judge build is extra in the pipeline.)

## End to end (s2_e2e.py = auto_e2e.main with batch_xfer, transfers deferred to one transfer_batch call)
Same rows (nlp status, per-plan final, final_fine) and the same best plan as the serial run (s2_record.py) on all seeds.
| seed | serial static + transfer (incl. judge build) | batched static + transfer | speedup | seed wall serial -> batched |
|---|---|---|---|---|
| pen s3 | 0.3 + 151.0 = 151.3 s | 0.4 + 17.8 = 18.2 s | 8.3x | 384 -> 234 s |
| screwdriver s10 | 0.2 + 181.4 = 181.6 s | 0.3 + 33.3 = 33.6 s | 5.4x | 406 -> 241 s |
| cube s40 | 8.5 + 31.7 = 40.2 s | 1.5 + 7.7 = 9.2 s | 4.4x | 409 -> 376 s |

## How auto_e2e.main should call it (integrator; s2_e2e.py is the working reference)
1. After `S, K_, B, AM, IKs` are built and before any sim_true / JAX computation (importing jax is fine, checked):
   `import batch_xfer as BX; pool = BX.SeedPool(S, AM, IKs, workers=8)`  (fork; workers share S/AM/IKs, use FastIK).
2. Judge: `sim = BX.sim_true_light` instead of simtools.sim_true (bitwise the same; metric stays simtools.metric).
3. Static checks: replace the per-candidate AM.static_grasp pair + seen_free block with
   `gen = BX.candidate_static(pool, B, [c for _, c in scored])` and per loop iteration
   `idx, ok_g, g0, rej = next(gen)`; `if rej: n_static_rej += 1; continue`; `gp, gr, gc = g0`.
4. Transfer: in the round loop, append `(row index, on, sol)` for nlp_ok plans instead of calling transfer(); after the
   candidate loop: `outs = BX.transfer_batch(pool, S, AM, IKs, B, [(on, sol) ...], sim, metric)` and fill rows / pick best
   in the same order (the loop's break rule uses only the NLP, so results are unchanged). With --shard, call transfer_batch
   per shard the same way. `pool.close()` at the end.
   (If plans should overlap with the NLP instead, pool.ik_many is the only part that needs the pool; the rollouts and the
   FPOS decision stay in the parent.)
Settings respected: ILC_PASSES, FPOS_PASSES, FPOS_MAX, MAX_DELAY, PACE read from auto_e2e at call time; AUTO_TRACE output
is not reproduced in transfer_batch (use the serial transfer() for traces).
| cube s42 (solved + robust; exercises dt/2) | 26.3 + 37.4 = 63.7 s | 2.9 + 7.6 = 10.5 s | 6.1x | 1377 -> 1574 s (NLP noise: 1257 vs 1521 s, shared node) |
Best controls saved by both paths: max |diff| 0.0 on all four seeds (results/s2/S2REC_* vs S2E_*); rows (status, final,
final_fine, fpos) identical. GATE: identical finals / decisions and 4.4-8.3x lower transfer + static wall per seed: met.
Seed wall is dominated by the abstract NLP (S1's workstream), so whole-seed wall drops 0-40%.
