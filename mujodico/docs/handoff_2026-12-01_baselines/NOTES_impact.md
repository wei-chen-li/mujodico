# IMPACT baseline (Li, Gong, Chalvatzaki, arXiv 2605.09127, RSS 2026) — 2026-12-01

## Install
- Fork with the JAX front end: `/storage/ice1/5/3/gchou3/ext_baselines/IMPACT` = github.com/wei-chen-li/IMPACT @
  `0740b67ca686db78c98566bb5d4ff1fb4be6617c` ("Add jax interface"). Remote `author` = github.com/JonasPflaume/IMPACT
  (fetched; HEAD a8333be). Fork base = author commit `092af26`.
- Solver core vs author: `git diff 092af26 HEAD -- impact_solver` changes only plumbing: a `buildFromFunctions`
  entry point (numeric callbacks instead of deserialized CasADi functions) and an `evaluation_owner_` lifetime holder.
  AuLa / BCD / Gauss-Newton / complementarity projection code is unchanged. Author commits after 092af26
  (c93fe43, a8333be) touch only `python/examples/allegro/*`. So the solver core is the official one.
- Venv (separate, because impact pins `casadi>=3.7,<3.8` and ROOT/.venv has casadi 3.8.2):
  `/storage/ice1/5/3/gchou3/ext_baselines/venvs/impact` (python 3.12.5 like ROOT, created `--without-pip`;
  packages installed with ROOT's pip `--python`). Contents: casadi 3.7.2 wheel + impact-solver 0.1.0 (built from the
  fork, `--no-deps`, scikit-build build dir in /tmp, Eigen 3.4.0 headers downloaded to /tmp only for the build, gcc
  12.3 / cmake 3.31). `zz_root_venv.pth` appends ROOT/.venv site-packages *after* the venv's own, so jax 0.11.2,
  mujoco 4.0.0, mujodico come from ROOT and casadi 3.7.2 shadows 3.8.2. No --system-site-packages.
- Files: venv 2716 (2658 = casadi wheel), clone 357. Build trees deleted. Total ~3.1k files.
- Check: `venvs/impact/bin/python -c "import impact, impact.jax; print(impact.config_to_dict(impact.AulaConfig()))"` works.

## Code
- `scripts/methods/impact.py` (make/solve). Imports the repo wrapper
  `mujodico.examples.methods.impact_contact_implicit.ImpactContactImplicit` unchanged
  (ContactImplicitTranscription, independent_next_state=False; task Q/R/Qf cost; multiple shooting).
- Run with the impact venv python:
  `venvs/impact/bin/python scripts/run_baseline.py --method impact --task PushBox2d --seeds 0,1 --label impact --out results/x.jsonl [--opt time_limit=1500 verbose=true <AulaConfig field>=v]`
- `scripts/impact_profile.py <Task>`: callback timings + check that the declared Jacobian pattern contains every true
  nonzero (PushBox2d: max |J| outside pattern = 0 at 3 random points).

## Config (paper Table II, CITO columns; everything else = AulaConfig defaults)
- `box` (PushBox2d and every task the paper did not run: Fingers*, Gripper*, Allegro*): rho_scale 1.1,
  safeguard 1e6, max_outer 1000, outer tol (h, g, comp) 1e-5, max_inner 50, inner_tol_final 1e-3, newton_max_iter 50,
  newton_tol 1e-6, newton_regularization 2e-5. Defaults kept: rho_*_init 1, rho_max 1e6, all *_scale 1,
  inner_tol_init 1e-2, use_saddle, forcing sequence.
- `T` (PushT*): same with newton_max_iter 200, newton_regularization 5e-5.
- `allegro_mpc` (Allegro CI-MPC column, as in the official python/examples/allegro/task.py) is available via
  `--opt family=allegro_mpc` but not used by default (it is a receding-horizon warm-start setting).
- Not used: the official example drivers' extra conditioning scales (25 / comp 0.1) and rho_max 200/1000, which were
  tuned for their own box/T models and are not in Table II.
- Init: X = task.xs_init (linear x0 -> goal on weighted coordinates; = IMPACT's own default guess), controls and
  contact forces all zero.

## Deviations
1. Model: this repo's MJX contact-implicit complementarity transcription (Anitescu pyramidal contact, the same
   family as the paper's Anitescu LCP), but on the full MuJoCo model of each task rather than the paper's
   hand-written planar box/T models; dynamics = MJX step, not their CasADi code.
2. Front end: the fork's JAX front end (impact.jax), not the author's CasADi models. Jacobians = dense `jax.jacfwd`
   handed to C++ as numeric callbacks.
3. Jacobian sparsity (performance only, values unchanged): the fork marks every row of a user cost_residual dense
   in all columns, which makes J_c^T J_c dense; the sparse saddle factorisation then dominated (T-hard 3.7 s of
   4.5 s per GN step; box 0.24 s). `_install_cost_sparsity` declares the per-knot block pattern of the wrapper's
   cost (verified superset of true nonzeros). Box factor time 1.23 s -> 0.007 s per 7 GN steps. `--opt sparse_cost=false` reverts.
4. Budget: wall-clock limit per solve (`time_limit`, default 1500 s) implemented by raising from the JAX callback
   wrapper after the deadline; the returned plan is then the last Gauss-Newton iterate (z at the latest Jacobian
   evaluation), status `aborted ... -> last GN iterate`, `timed_out=True`. The paper has no time limit (1000 outer).
5. Controls are clipped to task.u_bounds (u_clip_max recorded; 0 or ~1e-9 so far).
6. Plans are judged open loop under the honest true law (TGATE + SAP), which differs from the planning model.

## Smoke results (CPU, node load ~17-31 on 16 cores; results/impact_smoke.jsonl)
| label | task | seed | success | r | solve s | notes |
|---|---|---|---|---|---|---|
| impact | PushBox2d | 0 | no | 0.397 (= zero-control value) | 1537 | timed out after 2044 GN steps; ~30 outer; plan dyn defect 0.021, comp 1.7e-3, plan goal 5.6e-4 |
| impact | PushBox2d | 1 | no | 0.544 | 1539 | timed out, 2093 GN; defect 0.020 |
| impact | PushT2dHard | 0 | no | 3.16 (= zero-control value) | 1538 | timed out, 686 GN, ~16 outer; defect 0.15, comp 0.024 |
| impact_o30 | PushBox2d | 0 | no | 0.397 | 682 | max_outer 30, dense cost pattern |
| impact_o8 | PushT2dHard | 0 | no | 3.16 | 655 | max_outer 8, dense cost pattern |
| impact | FingersSphere2dRandomized | 0 | no | 0.066 | 1553 | timed out after only 112 GN steps; defect 0.16, comp 0.074 |
| impact | FingersSphere2dRandomized | 1 | no | 0.052 | 1551 | timed out, 114 GN; defect 0.16 |
| impact | GripperCubeLift | 40 | no | 0.638 | 1567 | timed out, 98 GN; defect 0.13, comp 0.053 |
(All six main rows ran concurrently on a loaded node; Fingers/Gripper at ~14-15 s per GN step.)

Reading: the AuLa iterates reach the goal in the *plan* early (plan_goal ~1e-4) by violating dynamics (defect
~0.02 on box, 0.15 on T) and x0 (fix_point ~0.02); with rho growing 1.1x per outer, the violations fall ~5% per
outer, and after ~30-50 outers (the budget) they are still ~1e-2. In the true rollout the pusher moves but never
reaches the box/T, so r equals the zero-control value. No converged solve in any smoke run.

## Runtime / what a full run needs
- Per GN step on CPU (after the sparsity fix): PushBox2d ~0.37-0.75 s wall (dense jacfwd over 1050 columns 0.15 s
  unloaded + residual/line-search/stationarity callbacks + Python/C++ crossing), PushT2dHard ~2.2 s (1970 columns).
  JIT compile of the callbacks ~15 s per solve (recompiled every seed because the wrapper rebuilds the stage).
- Box needed ~2000 GN steps for ~30-48 outer iterations and was far from the 1e-5 tolerances; convergence (if any)
  would need several hundred outers -> hours per seed on CPU. A full run needs either a GPU (the jacfwd is the bulk;
  expect perhaps 5-10x) or a structured per-stage Jacobian (vmap over knots instead of jacfwd over all of z, ~N x fewer
  model evaluations) — the latter would be a further front-end change. Without one of these, a full suite run is
  not practical within the 30 min/seed budget.

## Update 2026-12-01 late: structured (per-stage) Jacobian + GPU (user-approved)
### Structured Jacobian (`methods/impact.py`: make_structured_jacobian / _install_structured_jac; default `jac=structured`, `--opt jac=dense` = fork's jacfwd)
- Monkeypatch of `impact.jax.mpcc._core.build_subproblem_from_callbacks` (proxy object) that swaps only the
  `jacobian` callback. All other callbacks are the fork's own. No other dense Jacobian/Hessian paths are active:
  check_stationarity=False and max_stagnation_restarts=0 (defaults), so stationarity/objective-gradient callbacks are unused.
- Method: compressed forward mode on the declared sparsity pattern (knot-block cost pattern + the fork's stage
  pattern). Greedy colouring of the column-intersection graph (validity asserted per row). One vmapped JVP per colour
  of the *same* residual function, decompressed onto the pattern and written into a preallocated dense buffer
  (the C++ callback requires a dense n_res x n_opt array and reads only the pattern entries).
  Colours: PushBox2d 23, PushT2dHard 24, Fingers 64, GripperCubeLift 156 (vs n_opt 1050 / 1970 / 5014 / 5742).
- Check (a), values vs dense jacfwd at 3 random (z, p) per task (`scripts/impact_jaccheck.py values`, CPU):
  | task | n_opt | n_res | nnz | max abs diff | dense s/call | structured s/call |
  |---|---|---|---|---|---|---|
  | PushBox2d | 1050 | 2900 | 41k | 1.4e-17 | 0.178 | 0.0135 |
  | PushT2dHard | 1970 | 5340 | 80k | 2.2e-16 | 0.603 | 0.041 |
  | FingersSphere2dRandomized | 5014 | 11628 | 531k | 2.8e-17 | 4.54 | 0.209 |
  | GripperCubeLift | 5742 | 13092 | 1.35M | 4.5e-13 | 5.46 | 0.326 |
- Check (b), PushBox2d s0, 20 outer iterations, dense vs structured (`impact_jaccheck.py iterates PushBox2d 20`):
  identical stats (20 outer / 39 inner / 40 GN; objective 1.7102602061087389 vs ...735; dynamics viol 0.0382506081630225
  vs ...26; comp 1.40558107096e-05 both). Max |z_dense - z_struct| = 5.3e-14, max |u diff| = 2.7e-14.
  Wall time 65.1 s vs 24.0 s; summed callback eval time 13.8 s vs 0.62 s; factor 0.041 s vs 0.040 s.
- Check (c), per-GN-step timing: see the Jacobian table above (the Jacobian was the dominant cost: ~13-26x faster).
  Full-run per-GN wall (incl. residual/line-search evaluations) on CPU and GPU will be in the rows' `info.s_per_gn`
  (labels impact_cpu_struct in results/impact_smoke.jsonl; impact_gpu_smoke in results/impact_gpu_smoke.jsonl).

### GPU
- Allocation: job 7471657, coe-gpu, 1x H100 80GB (the h200 request was stuck on Resources and has been cancelled), 16 cores, 64 GB,
  3:30 h, started 22:08. Script: `scripts/impact_gpu.sh smoke|planar|gate` (impact venv, JAX_PLATFORMS unset,
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.3; smoke = 3 processes sharing the GPU: box 0,1 | T 0 then Gripper 40 | Fingers 0,1;
  time_limit 1500 s/solve). Logs: logs/impact_gpu_smoke*.log.
- Status at hand-back: GPU smoke and CPU structured smoke (PushBox2d 0,1; PushT2dHard 0) were running and had no rows yet.
  planar_push / gate suites were NOT launched. The allocation must be released (`scancel 7471657`) once the smoke finishes or if the suites are not run.

### GPU results (H100, job 7471657, 3.5 h, ended by time limit 2026-12-02 01:38; allocation released)
- Per GN step: GPU 4-7 ms vs per-stage CPU 10-19 ms (~2.3x); Jacobian 13-26x faster than dense jacfwd.
- Smoke (`results/impact_gpu_smoke.jsonl`): 0/6. Box 0.39/0.57 ("converged", plan_goal 0.37/0.57 = local optimum that
  never pushes the box); T s0 4.13 (max outer its); Fingers med 0.060 (1500 s cap); GripperCubeLift s40 0.64 (cap).
- planar_push (`results/impact_gpu.jsonl`): PushBox2d 0/6 (med r 0.479, 182 s); PushT2dHard 0/6 (med r 1.84, 572 s;
  only s5 converged, r 0.568 = its own plan_goal 0.565, so again a non-goal local optimum; s2/s3 hit the cap).
- gate: only 2 rows before the time limit (FingersSphere2dRandomizedHardLong s0/s1: 0.41/0.25, both capped at 1500 s).
  At ~1500 s per instance the 114-instance gate is ~48 GPU-hours serial; not attempted further.
