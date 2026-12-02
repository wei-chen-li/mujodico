# S1: batched ALPAS screening + IPOPT finetune for the automated abstract model (2026-12-02)

Files (new, owned by S1): scripts/auto/abstract_jax.py (model in JAX), scripts/auto/alpas_screen.py (solve_batch, finetune),
scripts/auto/auto_e2e_alpas.py (driver), dev helpers scripts/auto/s1_dump_specs.py, s1_test.py, s1_check.py.
Shared-file edit: abstract.AbstractModel.solve(..., init=None) (full warm start + optional 'ipopt' option dict; default
unchanged; original copy in results/auto/s1/abstract.py.orig).

## Log
- 09:00 baseline NLP cost (bench.jsonl): cube ILV3 s40-47 NLP 588-5503 s/seed (IPOPT ~0.1 s/it, many 1000-it caps);
  W4E pen 69-346 s/seed; screwdriver ILV3 748-6513 s/seed. Static grasp checks 140-170 s/seed (not S1's scope).
- JAX port checked against CasADi: all tagged row groups identical at the initial guess (pen s0).
- ALPAS exact Hessian (as on the hand-written models) DIVERGES on the automatic model (pen s0 spec 1: pinf 1.7 after
  600 its); mu_rule adaptive / reg 1e-4 / glob hybrid also diverge. Gauss-Newton (hess=gn) works: Allegro pen /
  screwdriver specs reach pinf 3e-5..1e-3 in 600 its (none meets the strict ALPAS convergence test; tol not needed) incl.
  specs where IPOPT hits its 1000-it cap. Cube specs: GN stalls at pinf 0.03-1 (one NaN); variants (adaptive mu,
  max_inner 20, 2000 its) do not fix it -> cube relies on the IPOPT fallback.
- Batch of 8 problems x 600 GN its: ~2-3 s on the H100 after compile; compile ~40-100 s (persistent cache keeps XLA
  compile; tracing/lowering still ~30 s per process).
- IPOPT finetune from the ALPAS point: mu_init 1e-4 (no bound push options) often slow (870 its); mu_init 1e-6 +
  bound_push/frac 1e-8 (slack too) better (47-380 its on pen). Finetune can also LOSE an accepted ALPAS point
  (screwdriver s3 spec 0: ALPAS vmax 3e-5 -> IPOPT max-iter 0.025) -> driver keeps the ALPAS plan then.
- CasADi expand=True (SX instead of MX, passed through the init hook) cuts IPOPT cost/iteration ~3-4x (1000 its: 17-24 s
  vs 54-114 s); fixed overhead ~8-10 s per solve (Opti build + expand). Same NLP but iterates differ by roundoff: cold
  solves with expand: pen 729 -> 1000 (max-iter, accepted 4.7e-3), 154 -> 347, cube 188 -> 223, screwdriver 634 -> 1000.
  NOTE for the integrator: expand alone would speed the IPOPT-only pipeline ~3x per iteration as well.
- Driver policy (auto_e2e_alpas.py): waves of candidates as the serial loop; ALPAS batch on the wave (+ interleaving
  rounds batched); pinf <= 1e-3 -> IPOPT finetune warm; else IPOPT cold (expand); keep ALPAS plan if the finetune is not
  accepted but ALPAS was. Dev run pen s0 (interleave 2): solved + robust (0.0033), abstract 175 s (94 s ALPAS incl. compile).
- gate launched (s1_gate.sh, labels S1_ILV3 cube / screwdriver, S1_W4E pen with AUTO_INTERLEAVE=0), pinned
  OBJPATH_COST=length ABS_RBOUND=0 so the nominal paths match the stored ILV3 / W4E rows.
- first gate attempt (S1_ILV3) crashed on 7/8 cube seeds: the integrator's concurrent abstract.py edit (row counter assert). auto_e2e_alpas.py now pins abstract to scripts/auto/s1_abstract_frozen.py (09:00 abstract.py + S1 hook; S1_FROZEN=0 to use the live file). Relaunched as S1G_ILV3 / S1G_W4E. Cube ALPAS mu variants (mu_min_far 1e-3, mu_decay 0.5) still pinf 3e-3..0.2: cube stays on the IPOPT fallback.
- per-process ALPAS setup cut: jax.export of the batched solve + rows (node-local cache IPPAS_JAX_CACHE/s1_export,
  keyed by structure / options / shapes / sources / abstract constants; flatbuffers vendored in scripts/auto/s1_pylib),
  row counts by jax.eval_shape (AlpasFast's eager evaluation cost ~10 s of GPU warm-up). First ALPAS batch of a process:
  38 s -> 13 s (warm caches), results bit-identical. Applies to the gate's screwdriver / pen runs (cube ran before).
- **Gate cube s40-47 (S1G_ILV3 vs ILV3): solved 1/8 = 1/8, robust 1/8 = 1/8 (s42 0.0060 robust); abstract wall 2509 s vs
  8359 s = 3.3x** (per seed 1.1-10x). Finals equal on s40-43, 45; better s44 (0.64 -> 0.042), s47 (1.41 -> 0.10); worse s46
  (0.026 -> 0.033, unsolved in both). Problem mix: 63 of 74 solves went IPOPT-cold (ALPAS pinf > 1e-3), 10 finetunes,
  1 ALPAS-kept: on the cube the speedup is CasADi expand (+ ~60-90 s ALPAS setup per seed, run before the export cache).
- S1X reference launched on c14 (S1_FT=cold: no ALPAS, IPOPT cold + expand) for pen s0-7 / screwdriver s0-7 to
  separate the ALPAS contribution from expand.
- **Gate screwdriver s0-7 (S1G_ILV3 vs ILV3): solved 4/8 = 4/8, robust 4/8 vs 3/8 (s2 now robust); abstract wall 1477 s vs
  6855 s = 4.6x** (2.0-14.6x per seed). s0 3.75 -> 0.034; s1 0.048 -> 0.063, s5 0.64 -> 0.70 (unsolved either way).
- **Pen s0-7 without ALPAS (S1X_W4E, IPOPT cold + expand, CPU node): 8/8 solved 8/8 robust, 325 s vs W4E 1094 s = 3.4x** -
  expand alone passes the pen speed gate.
- **Gate pen s0-7 (S1G_W4E vs W4E): 8/8 solved 8/8 robust (=); abstract 404 s vs 1094 s = 2.7x - speed gate missed**:
  per seed the ALPAS setup (13-27 s with 8 processes sharing the GPU) is a large share of the small pen NLP budget; the
  expand-only reference (S1X) got 3.4x on pen. Screwdriver expand-only (S1X_ILV3, 7 seeds): 3/7 solved / 3 robust vs
  ILV3 3/7, 2.7x - the hybrid (4.6x, robust 4/8) is better there.
- Prewarm: AS.prewarm(AM, T, N) loads the solver in a background thread right after the candidates are sampled (overlaps
  candidate scoring / static checks); summary field alpas_prewarm_s. Dev pen s1: batch 3.1 s, abstract 31 s (W4E 94 s),
  prewarm 44 s hidden (re-export after the code edit). Rerun of the full gate with the final code: S1G2_* (s1_gate3.sh).
- ALPAS-only plans (S1_FT=none; cold IPOPT only where ALPAS pinf > 1e-3): S1N_* on pen / screwdriver (s1_gate2.sh).
- **ALPAS-only plans, pen s0-7 (S1N_W4E): 8/8 solved 8/8 robust, abstract 185 s = 5.9x**, but per plan the ALPAS-only plans
  transfer worse: 3/8 solved vs 8/8 for the IPOPT-cold plans of the same runs and 7/7 for ALPAS+finetune plans (S1G).
  Seeds survive only because the other jitter fell back to IPOPT. Same lesson as the hand-written models (NOTES.md): keep
  the finetune.
- ALPAS-only screwdriver s0-7 (S1N_ILV3): 3/8 solved 3 robust (loses s2), 7.8x -> not adopted.
- Expand-only screwdriver s0-7 (S1X_ILV3, CPU): 4/8 solved 4 robust, 2.2x. So on the screwdriver the hybrid
  (4/8, 4 robust, 4.6x) is 2x faster than expand alone; on the pen expand alone is as fast (3.4x vs 2.7x); on the cube
  ALPAS does not converge and the gain is expand.

## How to switch auto_e2e.py to the hybrid (for the integrator)
1. Process setup: import alpas_screen BEFORE anything imports jax (abstract_jax sets JAX_ENABLE_X64=1 for the process;
   needed by ALPAS. The gate transfers ran under x64 with finals matching the IPOPT-only rows where plans matched; if
   S2's MJX batch transfer must stay float32, wrap solve_batch in jax.experimental.enable_x64() instead). Do not set
   JAX_PLATFORMS=cpu; put `jax.config.update('jax_default_device', jax.devices('cpu')[0])` so only ALPAS uses the GPU
   (S1_DEVICE=cpu forces ALPAS onto the CPU: slow, ~13 s / 600 its / problem).
2. After `C = PL.sample_grasps(...)`: `AS.prewarm(AM, T, C[0].shape[0])` (background thread; caches in
   $IPPAS_JAX_CACHE/s1_xla and s1_export, node-local).
3. In the candidate loop replace the AM.solve calls by AS.solve_hybrid(AM, specs, T, max_iter=NLP_ITERS,
   accept_viol=ACCEPT_VIOL) -> [(sol, alpas_sol)], sol in AM.solve format: round 0 = the candidate's env schedules
   (2 specs, one batch); each interleaving round = one batch over the still-live chains (spec = dict(on, env=env2, pts,
   nrm, grasp0, objp0=[p for p, _ in cur])). The JAX model never raises for a knot with neither support nor contact,
   so keep the explicit check (auto_e2e_alpas.py) or the try/except around a CasADi build. Rows / `pending` deferred
   batched transfers stay unchanged (the sol dicts are the same). With the AUTO_BATCH look-ahead, the static checks of
   several candidates are available early, so a wave of candidates can share one ALPAS batch (as auto_e2e_alpas.py does
   per wave); acceptance counting / stop rule unchanged.
4. Not ported: objR0 (AUTO_ROTINIT initial-guess rotation, abstract.py ~292-299; default off) - port into
   AbstractJax.initial_guess if it becomes default. ABS_RBOUND: read from AM.rbound (ported). The row-counter change in
   abstract.py is irrelevant to the port. Any new constraint in abstract.py must be added to AbstractJax.rows
   (s1_check.py compares all tag groups CasADi vs JAX at the initial guess).
5. Independent one-line win: CasADi `expand=True` in AM.solve's opti.solver plugin options cuts IPOPT time per
   iteration ~3x (S1X: pen 3.4x, screwdriver 2.2x, outcomes equal on these seeds). The hybrid uses it for every IPOPT call.
- **S1G2 pen s0-7 (final code): 8/8 solved 8/8 robust (= W4E); abstract 294 s vs 1094 s = 3.7x** (ALPAS batch 3-13 s; the prewarm thread, 17-45 s per seed, runs concurrently with candidate scoring and is not counted; counting it: 485 s = 2.3x).
- **S1G2 screwdriver s0-7: 4/8 solved, 4/8 robust (ILV3 4 / 3); abstract 1373 s vs 6855 s = 5.0x** (finals as S1G).
- **S1G2 cube s40-47: 1/8 solved, 1/8 robust (= ILV3, s42 0.0058 robust); abstract 2033 s vs 8359 s = 4.1x.** Finals vs
  ILV3: better s42-45, s47 (s44 0.64 -> 0.049, s47 1.41 -> 0.096); worse s40 (0.020 -> 0.032), s41 (0.037 -> 0.34),
  s46 (0.026 -> 0.033) - all unsolved in both. S1G (earlier code) had s40/s41 equal to ILV3: shared-file drift
  (plan / transfer edits by the integrator between runs) or GPU nondeterminism in the ALPAS points.
- Counting the hidden prewarm thread too: pen 485 s (2.3x), screwdriver 1517 s (4.5x), cube 2260 s (3.7x).

## Gate summary (final code, S1G2 rows; IPOPT-only = stored W4E / ILV3 rows)
| task | IPOPT-only solved / robust / NLP s | S1 hybrid solved / robust / abstract s | speedup (incl. prewarm) |
|---|---|---|---|
| cube s40-47 | 1 / 1 / 8359 | 1 / 1 / 2033 | 4.1x (3.7x) |
| pen s0-7 (no interleave, as W4E) | 8 / 8 / 1094 | 8 / 8 / 294 | 3.7x (2.3x) |
| screwdriver s0-7 | 4 / 3 / 6855 | 4 / 4 / 1373 | 5.0x (4.5x) |
Caveats: S1 runs on the GPU node's CPUs (8 cores, 8 seeds at once), baselines on CPU nodes; nominal paths pinned to
the baseline settings (OBJPATH_COST=length, ABS_RBOUND=0) and abstract.py pinned to the frozen 09:00 copy.

## Merge into auto_e2e.py (task 2, after the integrator's request)
- AbstractJax.initial_guess ports objR0 (AUTO_ROTINIT: OR from the nominal orientation; after the grasp knot the base turns
  rigidly with the object about its position); rbound read from AM (ABS_RBOUND=1 now default). s1_check.py vs the LIVE
  abstract.py (pen s0, cube s42, screwdriver s3; with and without objR0): initial guesses identical (0.0 diff) and every
  tag group equal -> PASS. Frozen copy no longer used (S1_FROZEN default 0).
- x64 confined: abstract_jax no longer sets JAX_ENABLE_X64; solve_batch / prewarm run inside jax.enable_x64(True) +
  default_device(GPU). The persistent-cache config is only set when the process has none.
- auto_e2e.py: AUTO_SOLVER=hybrid (default ipopt) - see the report for the exact diff (backup of the file before the
  merge: results/auto/s1/auto_e2e.py.before_s1). Smoke: pen s0 hybrid with all current defaults solved + robust (0.0033).
- Gate launched (s1_gate4.sh; current defaults, ABS_EXPAND=1 both arms, 4 seeds at a time, AUTO_WORKERS=2):
  S1H = hybrid on g11 (cube, pen) and g22 (screwdriver, stack); S1I = ipopt on c13-c16, c17 (CPU nodes).
- First S1H cube results were SLOWER than S1I (s40 564 s vs 313 s abstract) although the iterates are identical (cold
  solves). Cause: unequal hardware/concurrency - S1I runs on CPU-node jobs with 16 cores for 4 seeds, S1H on 8-core GPU
  jobs (4 seeds x (main + 2 pool workers + XLA threads)); plus the prewarm compile (first wave, export cache cold after the
  edits) doubles IPOPT time while it runs (measured: cold 1000-it solve 36 s during prewarm vs 18 s after; ALPAS batch
  2.9 s; IPOPT alone on g11 17 s vs 25 s on c13). Fair arm added: S1J = ipopt on the same GPU node and concurrency, run
  after S1H (s1_gate5.sh). S1I kept for outcomes.
- S1H screwdriver (first wave, old keep-ALPAS rule): 2/8 solved 1 robust vs S1I 3/8, 3. Mechanism (s4): on candidate 0 the
  finetune failed but the unconverged ALPAS points were "accepted" (vmax 1e-5 on the tagged rows) and kept -> 2 accepted
  round-0 plans -> the loop stopped before candidate 1, which is where the IPOPT arm found its solve (0.0047). Kept ALPAS
  plans never solved in any run (S1G: 0/9). Rule removed (S1_KEEP_ALPAS=0 default): a failed finetune counts as failed.
  S1H / S1J runs killed; restarted as S1H2 (hybrid) then S1J2 (ipopt) on the same node and concurrency (s1_gate6.sh):
  g11 cube + pen, g22 screwdriver + stack.
- Integrator: ABS_STALL default on (applies to both arms of S1H2/S1J2; init['casadi'] still passes through). Expand: integrator's clean A/B shows expand loses cube s42 robust (roundoff -> other local optima); expand stays off by default -> a no-expand pair (S1_EXPAND=0 ABS_EXPAND=0) to follow if time allows.
- **BUG found: ALPAS ran on the CPU in every driver run so far** (auto_e2e_alpas S1G/S1G2 too): xfer_tool's import chain
  (xfer_grip / xfer_allegro) does os.environ.setdefault('JAX_PLATFORMS', 'cpu') before JAX initialises, so no GPU was
  visible (dev scripts s1_test / s1_probe did use the GPU). The S1G2 speedups were with CPU ALPAS. In the merged
  pipeline the CPU ALPAS (XLA CPU threads, 8 x 25% each) competed with IPOPT on the 8-core GPU jobs -> S1H2 hybrid 4x
  slower than S1J2 on cube. Fix: auto_e2e.py sets JAX_PLATFORMS=cuda,cpu (setdefault) before importing xfer_tool when
  AUTO_SOLVER=hybrid; alpas_screen warns when no GPU is visible. Check (cube s47, warm caches): hybrid abstract 53 s
  vs ipopt 36 s - all cube problems go cold, ALPAS is pure overhead there (3 batches, ~5 s each + prewarm 9 s).
- S1J2 (ipopt+expand, same node / concurrency) cube s40-47 and pen s0-7 done; S1H2 (CPU ALPAS) cube / screwdriver / pen
  done with outcomes equal to the ipopt arms but 2.5-4x slower. Relaunched hybrid with GPU ALPAS as S1H3 (s1_gate7.sh,
  one warm-up run per node first); S1J2 screwdriver + stack after S1H3 on g22.
- Integrator gated rotation-following init per task (rot_init: orientation weighted and goal rotation > 0.2 rad; off for the lifts, on for the stack); hybrid_chains now takes rot_init. S1H3 cube/pen/screwdriver and S1J2 cube/pen ran with the old ungated ROT_INIT (consistent pair for cube/pen); screwdriver re-paired under the gate as S1H4 / S1J4 on g11 (s1_gate8.sh); S1H3 / S1J2 stack (rot on either way) on g22.
- **S1H3 (GPU ALPAS) vs S1J2 (ipopt), cube s40-47, same node g11 / concurrency, both expand + STALL + ungated rot init:
  identical finals on all 8 seeds (0/8 solved both); abstract 1135 s vs 852 s -> hybrid 0.75x (0.69x with prewarm).**
  On the cube nearly every problem goes to the cold fallback; the hybrid only adds the ALPAS batches (~4-5 s per round)
  and the prewarm. The ipopt arm itself is now 107 s/seed (expand + STALL + rot init; ILV3 was 1045 s/seed).
- S1H3 screwdriver s0-7 (ungated rot): 5/8 solved 5 robust, abstract 1349 s (+389 s prewarm, cold export cache on g22).
  Its clean ipopt pair is S1H4/S1J4 (gated rot init) on g11.
