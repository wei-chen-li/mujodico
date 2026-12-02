# Fast SA-1 stage-LP solver (2026-12-01 night)

Code: `scripts/auto/block_ipm.py` (solver), `scripts/auto/lp_ipm.py` (drop-in `solve_decomposed_ipm(B)` for
`lp.solve_decomposed(B)`), `scripts/auto/pdlp_batch.py` (first-order baseline). Test data and scripts: `lpspeed/`.
`plan.py` is NOT switched over (another session was editing it); to use: `import lp_ipm; r = lp_ipm.solve_decomposed_ipm(B)`
(same keys: status, wall, a, fn, slack; also iters, err, n_distinct, t_build, t_solve). Needs a GPU and fp64 (H100/H200).

## Facts about the LP
- The 15 stage LPs of a seed share matrix, cost and rhs, and so do all seeds of a task (CubeLift s40-47, bar s0-1 checked).
  Only bounds differ (reach availability, rest). Distinct stage LPs: 4-5 per seed; 5 cube seeds 75 -> 15; 2 bar seeds 30 -> 8.
- Per stage: 52 worlds x 255 vars + 52 activities (cube K12); 78 x 312 + 78 (bar K12). Every inequality row is local to one
  world (+ activities); only equalities link worlds (consistency / symmetry, 1440 of 1804 cube rows; many are redundant).
- Old builder cost: ~1.2 s per stage build (cube), 2.2 s (bar); `lp_ipm` builds once and derives the stage bounds
  (`stage_bounds`, checked equal to the builder on all 15 stages).

## Solver comparison (distinct stage LPs; reference = Gurobi barrier, 2 threads, no crossover)
| | cube K12, 15 LPs (5 seeds) | bar K12, 8 LPs (2 seeds) |
|---|---|---|
| HiGHS dual simplex / IPM (per seed, 5 LPs) | 43 s / 10 s | - / 47 s |
| Gurobi barrier serial | 25 s | 43 s |
| PDHG / PDLP / reflected Halpern (GPU, fp32 or fp64), 30k it | no LP converged; obj err 5-17% | - |
| OSQP (ADMM) | 11k-45k it, 57-224 s per LP | - |
| **block IPM, H200 fp64, one batch** | **1.4 s, obj err <= 8e-5** | **3.7 s, obj err <= 7e-4** |
End to end per seed (build + solve, compiled): 1.3-2 s vs HiGHS 8 procs 42 s on the GPU node; prior a within 0.01 of HiGHS.
Compile ~6-7 s per batch-size bucket (4/8/16/...), persisted in IPPAS_JAX_CACHE.

## Why first-order methods fail here
fp32 and fp64 PDHG follow identical trajectories, so it is not precision: the duality gap converges slowly (degenerate
McCormick / world-copy LP, large optimal face, slack penalty 100 vs unit costs). The ||q||-relative 1e-4 test also let 9%
objective errors through; use an inf-norm primal test.

## Block IPM
Mehrotra predictor-corrector, LS (Mehrotra) starting point (the naive start threw x to 1e3 and took 25+ extra iterations),
reg_p 1e-8 / reg_d 1e-6 (redundant equalities), NaN guard (freeze LP at the last iterate). Newton step: batched Cholesky of
the world blocks, F = L^-1 [H_wg | A_w'], Schur on (activities 52 + equality multipliers 1804): P (52^2) and N (1804^2).
6-39 iterations.

## fp32 (open)
Pure fp32 and mixed (fp32 factor + fp64 iterative refinement) break down at mu ~ 5e-3: P = H_gg - sum F_g'F_g cancels
(entries ~1e5 -> ~1), so its fp32 Cholesky fails (world-block factors are fine). Regularizing P by erel x diag(H_gg) with
4 refinement steps: erel <= 1e-4 still breaks; 1e-3 runs 30-50 iterations but the dual diverges. Options not tried:
(a) eliminate the activities first / reformulate the Y <= a, Y >= a_w + a - 1 rows so the stiff (Y - a) direction is not
cancelled; (b) compute F_g and P in fp64, keep the rest fp32; (c) bounded complementarity map of arXiv 2605.17913 (QP IPM
in f32; does not address this Schur cancellation directly). On H100/H200 fp64 is full rate, so fp32 only matters on
fp64-weak GPUs (ice-bw-gpu RTX PRO).

## v2 (2026-12-02 early): structure + pipeline (block_ipm2.py, lp_ipm.py rewritten; v1 via LP_IPM_VER=1)
Profile of v1's Newton step (cube / Allegro batch, ms): H dense einsum 4.0/4.0, world chol 1.8/2.1, trsm F 8.1/17.2,
C = F'F 3.4/16.6, Schur scatter 2.6/7.0, dense chol of the equality Schur 7.1/32.2.
Aeq has full rank (1804/1804): no dependent rows to drop. Changes:
1. presolve: the 864 (cube) / 2160 (bar) symmetry rows Y^(i,j)_(i2,j2) = Y^(i2,j2)_(i,j) merged into one shared (global)
   variable; consistency rows then touch one world.
2. two-level elimination: world-local equalities (balance, own copy) solved inside the world block (world KKT); rows with
   > 8 globals (consistency) and the force-agreement rows stay in the dense Schur: 1804 -> 580 rows (+ 916 globals),
   4146 -> 1446 (+ 2238 globals).
3. worlds padded in size groups (slot-0 worlds touch 3x more force rows than the rest).
4. H = G'DG from fixed pair lists (one segment_sum) instead of dense einsums; recursive block triangular inverse (GEMMs)
   for world factors and for P (P^-1 Q' becomes GEMMs); linking columns are scaled unit vectors in every world, so their
   part of Hinv B and of C are gathers.
5. Gondzio correctors (2) + tol 1e-4 (runs at 1e-5 stall near gap 1e-4 anyway): max iterations 39 -> 28 (cube), 44 -> 31.
Solver only (all distinct LPs, H200 fp64, compiled): cube 15 LPs 1.39 s (v1) -> 0.57 s; bar 8 LPs 3.67 -> 1.49 s; obj
err vs Gurobi <= 1.3e-4 / 1.1e-3. Per iteration: factor 12.7 / 31.9 ms, one solve 1.7 / 3.8 ms (whole batch).
Pipeline (lp_ipm): structure cache (in-process + disk, keyed by builder inputs rounded to 1e-9 + source hash of
wrench_lp_sa1 / lp._stage / solvers), solution cache by bound pattern (disk npz), solve_many(Bs) batches seeds,
persistent XLA cache fixed (enable_persistent_cache resets JAX's cache state; before, it silently stayed disabled when
other code compiled first). Default disk cache /tmp/$USER/lp_ipm_cache (node-local).
Cube end to end (fresh caches): first seed 5.9 s (3.3 s structure + compiled-solver load) vs HiGHS 8 procs 41.4 s,
prior within 0.009; later seeds 0.24-0.30 s each; 10 new seeds in one call 5.1 s (17 new LPs). First compile of a batch
size ~25 s, once per node (persisted).

## Prior worker for plan.py (2026-12-02)
`scripts/auto/lp_prior_worker.py` (+ `lp_prior_worker.sh`, sbatch header for one H200) computes plan.py's LP priors for
many seeds in ONE GPU process and writes plan.py's own cache files `results/auto/lp_<task>_<seed>_K<K>.npz` (a, slack;
+ solver='lp_ipm', err, stage_obj). plan.py is unchanged: it loads the file and skips HiGHS; a seed the worker could not
solve (KKT error > 1e-2 after retry) is not written, so plan.py falls back to HiGHS. Existing files are kept (--force
overwrites). Usage, before launching plan.py arms:
    sbatch mujodico/docs/handoff_2026-12-01_pop/scripts/auto/lp_prior_worker.sh GripperCubeLift:40-79 AllegroBBarLift20H:0-19
Steady state in one process: ~0.06 s/seed batched (cube); per process ~2 s structure load + ~2 s compiled-solver load;
first compile of a new batch size ~25-40 s once per node (XLA cache). Scene/Kin/build run in a CPU spawn pool
(cube 40 seeds 18 s, bar 20 seeds 12 s). Tested: cube 40-79 + bar 0-19 -> 60/60 priors; matches the existing HiGHS cache
files (seeds 40, 41: max |a diff| 0.009 / 0.007, same slack).
Retry: LPs ending with KKT error > 1e-3 are re-solved once (no Gondzio, tol 1e-5, reg 1e-7/1e-5, 120 it); better result
kept. Fixed cube seeds 69 (gap 1e-2) and 71 (5e-2).
Caveat: the IPM prior is an interior point of the (degenerate) optimal face, HiGHS returns a vertex; differences in a are
<= 0.01 on the seeds checked, but plan.py results on new seeds will come from the IPM prior.

## Round 3 (2026-12-02): compaction, zero-variable presolve, blocked Cholesky — small gains
Per LP-iteration cost (factor + 4 solves) / batch, H200 fp64 (lpspeed/prof4.py):
| config | cube B16 | cube B64 | bar B16 | bar B64 |
|---|---|---|---|---|
| none | 1.30 ms | 0.94 | 4.61 | 3.88 |
| + presolve of always-zero vars (cube nw 255->207, bar 312->264) | 1.10 | 0.74 | 4.17 | 3.39 |
| + GEMM-blocked Cholesky of P / N | 1.14 | 0.75 | 4.01 | 3.25 |
- The GPU is latency-bound at these sizes: per-LP cost falls 4x from B1 to B64 (cube 4.2 -> 0.94 ms). So
  compaction (repack unfinished LPs every 6 iterations) saves little: shrinking 16 -> 4 lanes only halves the step time;
  plus chunk sync and new-bucket compiles. End to end: worse at B15, -9% on the bar at B32. Default: only for B >= 32.
- Presolve (presolve_fixed: lb = ub = 0 in every LP + implied zeros via single-free-variable rows with h = 0) cuts the
  per-iteration cost 15-20% but adds 8-13% iterations (different Ruiz scaling); end to end cube -20%, bar +14%.
  Default OFF (LP_IPM_FIX0=1 enables; only bound-invariant columns are removed, valid across seeds).
- Blocked Cholesky: -4-5% on the bar's 2238-global block only; applied for size >= 1500 (IPM_BCHOL_MIN).
- Biggest remaining lever: batch size (whole tasks / several tasks per call: B64 is 1.4x cheaper per LP than B16), then
  kernel count (fusing the world-block pipeline, e.g. a Pallas kernel), not flops.

## Next
- (optional) call lp_ipm directly from plan.py on GPU runs;
- presolve without the iteration penalty (Ruiz scaling from the unreduced matrix);
- compile time (~25 s per batch-size bucket): Gondzio loop and group loop are unrolled; a lax.fori_loop over correctors
  would shrink the graph;
- remaining per-iteration cost: world Cholesky + Hinv GEMM, dense chol of P (2238 globals on the bar) and N;
- fp32 options above.

## Startup cost (2026-12-02 pm): executable cache, traced settings, warm-up thread
Bench: lpspeed/t_compile.py (cold = empty caches, warm = 2nd process), lpspeed/compile_bench/ (orig = code before this
change; run_bench.sh, t_run.py). H200, B16, fp64:
| | cube cold | cube warm process | bar cold | bar warm process |
|---|---|---|---|---|
| before (main + retry-settings + re-solve) | 46.3 s | 10.9 s | 71.3 s | 19.2 s |
| after | 33.5 s | 6.7 s | 56.5 s | 12.9 s |
Compile of the main solver: cube ~30 -> 27 s, bar ~47 -> 44 s (Gondzio fori_loop + one entry point); the retry-settings
solve no longer compiles (cube 7.9 -> 0.7 s, bar 12.8 -> 2.6 s); executable load from disk 0.3-0.5 s (no retrace).
Run time per solve unchanged (cube 0.65 s, bar 2.3 s at B16, t_run.py). Iterations / errors identical.
Worker (GripperCubeLift:40-49, 25 LPs, empty caches): 157 s -> 39 s cold; 20 s -> 10.5 s with executables cached.
Changes:
1. block_ipm2: settings (tol, reg_p, reg_d, max_it, n_gondzio) are traced arguments (prm) -> one executable per
   (task structure, batch size) serves main and retry solves. Gondzio correctors in a lax.fori_loop (one ksolve copy).
   No-compaction solves use ONE jitted entry ('full' = start + while_loop + errors) instead of init/step/fin.
2. Executable cache: compiled executables serialized (jax.experimental.serialize_executable) to LP_IPM_EXE_CACHE
   (default results/lp_ipm_exe, on scratch = shared across nodes; ~0.7-1 MB, 1 file per task x batch size x GPU kind).
   Key = block_ipm2.py source + jax/jaxlib version + device kind + IPM_* / XLA_FLAGS env + graph sizes + arg shapes.
   A hit skips tracing and compiling. LP_IPM_VERBOSE=1 prints load/compile times. The XLA persistent cache stays as
   fallback.
3. Compaction now OFF by default (IPM_CHUNK=0; IPM_CHUNK=6 restores it): at B32 it compiled init + step at 32/16/8/4
   (cube worker: 114 s solve cold, 7.2 s warm vs 1.4 / 1.2 s without).
4. lp_prior_worker: a thread loads the LP structure once the first seed is built and, once half the chunk's seeds are
   in, compiles/loads the solver for the extrapolated batch size (lp_ipm.warm) while the CPU pool finishes.
Caveats: any edit to block_ipm2.py invalidates the executable AND lp_ipm structure caches (source hash). Bad node:
atl1-1-03-014-16-0 H200 fails cuInit under JAX (CUDA_ERROR_NO_DEVICE) -> silently falls back to CPU.
