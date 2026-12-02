# GCS-SDP baseline (Graesdal et al., RSS 2024, arXiv 2402.10312): notes, 2026-12-01

## Install
- Official code: github.com/bernhardpg/planning-through-contact, branch `rss24-towards-tight-convex`, commit
  `505ddee4871e86d40045f0891fa0686154984f58` (2024-05-21). Cloned to `/storage/ice1/5/3/gchou3/ext_baselines/planning-through-contact`.
  The plain clone failed on git-LFS smudge for a few notebooks. I restored the worktree with the LFS filter off, so 6
  LFS pointer files (notebooks and figures, not code) stay as pointers. Files: `find planning-through-contact | wc -l` = 496 (258 MB, mostly .git).
- Venv: `/storage/ice1/5/3/gchou3/ext_baselines/venvs/ptc` (PACE python 3.12.5, no system site packages). It holds
  6604 files (484 MB). Contents: drake 1.40.0 (bundles MOSEK and SNOPT), numpy 1.26.4, matplotlib, tqdm, pydot,
  hydra-core, omegaconf. I skipped pygame, opencv, ffmpeg, underactuated and pytest because the planner never imports them.
  pip cache: /tmp/$USER/pipcache.
- MOSEK: `MOSEKLM_LICENSE_FILE=~/mosek/mosek.lic` (the method sets it). SNOPT ships with the drake wheel and needs no license.
- Drake version (deviation): poetry.lock pins drake 1.28.0, and the README asks for a custom Drake fork
  (bernhardpg/drake@towards-tight-convex-relaxations, built from source). Neither is usable here:
  - There is no cp312 wheel for drake 1.27-1.39 for this glibc (2.34).
  - drake 1.26 lacks `GraphOfConvexSets.SamplePaths`.
  - Building the fork from source is far over the file-count and time budgets.
  So I used upstream drake 1.40.0, which has the GCS features the fork added (SamplePaths, convex-restriction
  rounding). One debug assertion breaks under it (`assert_nan_values`: off-path vertex variables are NaN), because newer
  drake no longer binds off-path variables at all. I set it to False. That is a pure check and does not change the result.
- Two shims sit in the worker, not in the repo. PACE python has no `_tkinter`, so a stub `tkinter` module is injected
  (the planner imports it only for its 2D viewer). `MPLBACKEND=Agg`.

## Their own example (pipeline check)
`scripts/planar_pushing/create_plans.py --body {box,tee} --num 1 --traj 0 --seed 1 --save_analysis`, run through a
wrapper (/tmp/claude-3506753/ptc_run/run_example.py) that only sets `assert_nan_values=False`. Planning and rounding
succeed; only the final .mp4 export fails (no ffmpeg on PACE).

| slider | relaxed cost | restriction (binary-flow) cost | rounded cost | gap | MOSEK | wall total |
|---|---|---|---|---|---|---|
| box (0.2 x 0.2) | 55.71 | 56.17 | 56.84 | 2.0 % | 18.3 s | 74 s |
| tee (default) | 55.83 | 57.86 | 59.20 | 6.0 % | 250 s | 6.8 min (2 runs in parallel) |

Paper Table I (M1 Max laptop): box SDP 7 s, gap 8.3 %; tee SDP 84 s, gap 10.4 %. So the gaps reproduce in kind. Our
login node is about 3x slower on the SDP.

## Code
- `BL/scripts/methods/gcs_sdp.py` provides `make` / `solve`. It runs the main venv and calls the worker as a
  subprocess, then retimes the plan and transfers it.
- `BL/scripts/gcs_sdp_worker.py` runs in the ptc venv. It builds `PlanarPushingPlanner(config)` from the repo and runs
  `plan_path` split into stages so each can be timed:
  1. relaxed GCS SDP with MOSEK;
  2. `SamplePaths` (100) plus `SolveConvexRestriction`;
  3. SNOPT nonlinear rounding from the first row of each restriction;
  4. best rounded path.
  It returns the trajectory sampled every 0.01 s of plan time (slider pose, body-frame pusher point, mode, forces)
  and an info dict with the relaxation cost, rounded cost, gap, mode sequence and times.
- Options are documented in the module docstring. They include `frame` (body/world), `c`, `mu_p`, `v_free`, `settle`,
  `ff`, `timeout_s`, knot/time overrides, and `cache_dir` (diagnostics only).

## Configuration used (repo default = `get_default_plan_config(hardware=False)`, what `create_plans.py` uses)
- 3 knot points per contact mode (4.0 s), 3 per non-collision mode (2.0 s), band sparsity on, no teleportation,
  entry/exit subgraphs on, `lam_min/max` 0/1.
- Costs: contact `keypoint_arc_length` 10, `force_regularization` 1e5, `keypoint_velocity_regularization` 100,
  `time` 1. Non-collision `distance_to_object_socp` 0.1, `pusher_velocity_regularization` 10, `pusher_arc_length` 10.
- Solver: MOSEK tolerance 1e-4 for the relaxation (presolve off) and 1e-5 for the restrictions; 300 s MOSEK cap;
  `rounding_steps` 100; SNOPT feasibility/optimality tolerance 1e-5.
- Knot-count discrepancy: the paper's Table II caption says "33 knot points are used for each mode". The repo
  default is 3, and the repo's tightness plot and tests use 4. I used the repo default. A 6-knot sensitivity run could
  not be finished (memory, see Blockers).

## Deviations (model and task translation)
1. **Dynamics.** Their plan is quasi-static with an ellipsoidal limit surface and sticking contact. Our tasks are
   second-order MuJoCo: the slider has viscous damping on x, y and yaw (20, 20, 0.4), mass 4.8 kg (box) or 2.5 kg (T),
   and no table Coulomb friction. The judge is the honest true law.
2. **Limit-surface constant c is matched, not the paper's 0.3.** Their model is v = f / f_max^2 and
   omega = tau / tau_max^2, with tau_max = f_max * r_max * c. Our damping gives v = f/20 and omega = tau/0.4, which
   requires r_max * c = sqrt(0.4/20) = 0.1414. That gives c = 0.645 for the box (r_max = 0.219) and c = 0.527 for the
   T (r_max = 0.268). `c=0.3` is available as an option but was not run.
3. **Pusher-slider friction.** Ours is frictionless (condim 1). `mu_p = 0` makes the friction cone an equality, and
   the repo's SDP code rejects that ("all bindings must be either eq or ineqs"). So I used the paper value
   mu_p = 0.05 (repo non-hardware default is 0.1). The plan still assumes sticking contact, which our frictionless
   pusher cannot provide.
4. **Table friction and mass** stay at the repo values (0.5, 0.1 kg). In the quasi-static model they only set the force
   units (f_max) that the cost weights were tuned for. Our dynamics have no Coulomb table friction to match.
5. **Geometry.**
   - Box: Box2d(0.30, 0.16), the same as ours.
   - T: TPusher2d with both boxes scaled 1.2x (bar 0.24 x 0.06, stem 0.06 x 0.18), which is exactly our T.
     `com_offset` is overridden to (0, -0.06) from the bar centre, so the planner frame is our body/hinge frame. That
     point is the centre of our damping, i.e. the point our quasi-static behaviour rotates about. The true uniform-mass
     COM is 0.0086 m higher; the repo hard-codes the default T's COM -0.0429, which a subclass overrides.
   - Pusher radius 0.03 (repo 0.015).
6. **Start/goal.** Slider start = x0[2:5], goal = (0, 0, 0). Pusher start = x0[0:2] in the world frame. Pusher goal =
   pusher start (paper/repo protocol: the pusher returns to its start).
7. **Retiming.** Their plan has fixed mode durations: box plans run 20-26 s (2-3 contact modes x 4 s plus
   non-collision modes); T plans run 26-40 s. Our horizons are 4 s (box) and 7 s (T). Plan time is mapped to our time
   as follows:
   - Non-contact segments before the last contact mode take max(L/0.4 m/s, 0.05) s, where L is the pusher path length.
   - Contact segments share the rest of H*dt - 0.3 s (the 0.3 s is left for settling) in proportion to their plan
     durations.
   - Trailing non-contact segments (the pusher's return) run at 0.4 m/s and are cut off by the horizon.
   - A uniform-scaling fallback applies if the contact time would be < 0.5 s; it was not triggered in the smoke runs.
   Quasi-static plans are rate-independent, so this is legal in their model. In ours it is not: retimed contact
   segments need pusher speeds of 0.77-1.6 m/s, while the ctrlrange is 0.5 m/s.
8. **Transfer.** Uses `xfer_pusht.py`'s `desired` / `track` / `TrueLaw` unchanged (true law, x64, dt 0.05), recorded
   as open-loop us.
   - segs = consecutive 0.01 s plan samples: (t0, t1, slider pose, body-frame pusher point, body force).
   - No visibility-graph routing: GCS non-collision modes are already collision-free around the inflated slider.
   - Force feedforward = 20 * planned slider velocity (our damping force; option ff=none). Their quasi-static force
     units do not transfer.
   - Two tracker modes, both from xfer_pusht. `body` (xfer default and module default) does deadbeat tracking of the
     planned body point on the simulated slider. `world` tracks the planned world pusher path with K = 10.
     Both were run on the smoke seeds.

## Smoke results (`results/gcs_sdp_smoke.jsonl`; success = r <= 0.01 at dt; r at dt / dt/2)
| task | seed | label | success | r (dt) | r (dt/2) | relaxed | rounded | gap | contact modes |
|---|---|---|---|---|---|---|---|---|---|
| PushBox2d | 0 | world / body | no / no | 0.028 / 0.104 | 0.028 / 0.103 | 124.5 | 128.6 | 3.3 % | 2 |
| PushBox2d | 1 | world / body | no / no | 0.201 / 0.341 | 0.202 / 0.339 | 207.2 | 211.2 | 1.9 % | 3 |
| PushBox2d | 2 | world / body | no / no | 0.437 / 0.058 | 0.445 / 0.239 | 105.6 | 111.7 | 5.7 % | 3 |
| PushT2dHard | 0 | world / body | no / no | 1.77 / 2.22 | 2.49 / 2.64 | 107.4 | 137.6 | 28.0 % | 3 |
| PushT2dHard | 1 | world / body | no / no | 2.87 / 0.248 | 2.83 / 1.87 | 142.9 | 167.7 | 17.3 % | 4 |
| PushT2dHard | 2 | world (x2) | worker killed (SIGKILL / OOM) | 1.51 (zero controls) | | | | | |

**0/6 success** with either tracker. The planner itself succeeded on 5/6: relaxation, rounding, and a plan ending at the
goal pose. The T run that did not finish (seed 2) was killed for memory.

Timing (wall, login node, with 3-4 runs sharing 16 cores; T rows ran 3 in parallel):
- Box: SDP 31-58 s (MOSEK 23-43 s); rounding (100 restrictions + SNOPT) 27-57 s; worker 75-125 s. Box seed 0 run
  alone: worker 102 s (SDP 54 s, rounding 41 s).
- T: SDP 356-366 s (MOSEK 277-287 s); rounding 39-51 s; worker 416-438 s.
- Transfer (tracking): about 7 s on the first seed (jit), then about 0.1 s.
- The `solve_s` of rows marked cached in info is not a real solve time; the body rows reuse the world rows' plans.

## Diagnostics (not in the smoke file; /tmp/claude-3506753/ptc_run)
- Horizon is the binding constraint on PushBox2d. Same plans, horizon x3 (12 s), judged at dt:
  - body tracker 3/3 under 0.01 (r = 0.006, 0.008, 0.004);
  - world tracker 2/3 (0.004, 0.007, 0.51).
  In the real 4 s the slider lags the plan: on seed 0 it reaches yaw -0.19 against the plan's 0. The retimed contact
  segments ask for pusher speeds above the 0.5 m/s limit.
- PushT2dHard: the plans are dynamically coarse. With 3 knots per 4 s contact mode, seed 0's last mode turns the T
  by 2.3 rad in 2 knot intervals, pushing at the bottom corner of the stem's side face with an assumed sticking
  contact. In our sim the frictionless pusher slides and the T stalls at yaw -2.02. Tracking error was 1-4 mm
  throughout, so this is a model mismatch, not tracker error. A longer horizon does not fix it:
  - x3 horizon: seed 0 r = 2.06 (body) / 2.76 (world); seed 1 r = 0.032 (body) / 2.88 (world).
  - PushT2dHardLong (H 220): seed 1 body r = 0.054.

## Blockers / caveats
- **Memory.**
  - PushT2dHard seed 2's relaxed SDP went past 17.5 GB RSS before the solve finished. It was killed twice by the system
    (SIGKILL) and once by me.
  - A 6-knot box run reached 15 GB during rounding; I killed it.
  - This breaks the "RSS < 8 GB on this node" rule. T runs (and any knot-count increase) need a compute node with
    ≥ 32 GB and should run one at a time.
  - I did not measure the peak RSS of T seeds 0/1; they finished while running 3 at a time.
- The paper's stated 33 knots per mode cannot be checked against the repo (default 3). Higher knot counts look
  infeasible in memory on this node.
- Success here is limited by the model and horizon mismatch (quasi-static, fixed 4 s modes, sticking contact versus
  our 4-7 s dynamic, frictionless task), not by the solver. I did not tune further on the success metric.

## Full run estimate (SUITES['planar_push'] = PushBox2d 0-5, PushT2dHard 0-5)
- PushBox2d: about 1.5-2 min per seed, so about 12 min for 6 seeds in one process (memory about 2-4 GB at the
  default 3 knots).
- PushT2dHard: about 7 min per seed uncontended (MOSEK about 4-5 min), so about 45 min sequentially. Peak memory can
  exceed 17 GB, so this needs a CPU compute node (salloc, ≥ 32 GB, 16 cores) with one seed at a time, not the login node.
- Command (both trackers):
  `run_baseline.py --method gcs_sdp --suite planar_push --label gcs_sdp_body --opt frame=body`
  (and `frame=world`). With `cache_dir=<node-local dir>`, the second label reuses the first label's plans.
- Expected outcome from the smoke runs: about 0 successes at the task horizons on both tasks.
