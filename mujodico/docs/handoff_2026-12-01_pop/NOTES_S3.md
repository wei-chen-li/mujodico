# S3 log: old 2D tasks through the automated stages (HANDOFF_speed_and_open_issues.md, workstream S3)

Tasks: PushBox2d, PushT2dHard, PushSphere2d, FingersSphere2dRandomizedHard, seeds 0-7; base-law judge (simtools.sim_true
without the TGATE / TRUE_STEP patches); solved = final < 0.01; robust = also < 0.01 at dt/2 (chain.fine_task: timestep / 2,
horizon x 2, contact time constants floored at 2 x the original dt, as pace_tasks.fine_tc).

## Hooks in shared files (each leaves the current tasks' behaviour unchanged)
1. `scripts/auto/scene.py` load_task: `'extra_tasks'` appended to the modules imported before lookup (registers PushT2d*,
   PushBox2dYaw05 into benchmark_ippas._EXTRA_TASKS; nothing else). Backup: scripts/auto/.scene.py.preS3.
2. `scripts/auto/auto_e2e.py` main(): right after argument parsing and BEFORE the honest-law patches are enabled:
   `import chain; if chain.dispatch(a.task, a.label): return` - dispatch() loads the task and returns False unless the
   task has a chain object and no cost-weighted free body. Backup: scripts/auto/.auto_e2e.py.preS3.

## New module: scripts/auto/chain.py (design in its docstring)

## 2026-12-02 log
- 09:05-10:30 build + debug on PushBox2d s0 / PushSphere2d s0 (dev label S3dev).
  - Scene: chain objects detected on all 4 tasks, none on GripperCubeLift / AllegroPenBoardLift20; symbolic FK matches
    mj_kinematics (err 1e-16); planar detected (nz = z); frictionless (condim 1) on the pushers, mu 0.2/(1+0.3) on fingers.
  - NLP lessons: (i) a contact-normal condition alone has no gradient on flat faces (restoration stalls when the core sits
    beside the wrong face) -> half-space "core on the region's side" (linear) + normal cone 0.9; (ii) Opti inequalities are
    not variable bounds, an L1 slack split became unbounded -> quadratic elastic slack on the balance rows; (iii) robot
    inertia via finite differences let the plan exploit u = v + (M a + f)/kv -> robot quasi-static (servo tc << knot);
    (iv) a straight joint-space reach estimate ignores going around the object -> collision-free travel time (RRT-connect
    in joint space, time metric at the actuators' speed bound) for reach and region-to-region switching.
  - Box with yaw: frictionless single-face pushing plans with large rotation often stall in IPOPT (max-iter, balance
    residual 0.1-1.5 N) although the same model converges on translation-only pushes and on the sphere.
- ~09:45 first batch S3A (stages + p0 / ILC / 4 guarded re-plans, no polish), base law:
  | task | solved | robust | finals |
  |---|---|---|---|
  | PushSphere2d s0-7 | **8/8** | **8/8** | 0.0012-0.0063 |
  | PushBox2d s0-7 | 0/8 | 0 | 0.016-0.40 |
  | PushT2dHard s0-7 | 0/8 | 0 | 0.08-3.6 (s5, s6 no accepted plan) |
  T s1: the plan reaches the goal in the model (plan goal 0.000, one contact region for the whole push) but the open-loop
  rollout ends at 1.08: model / simulator mismatch; 4 re-plans from rollout states bring it to 0.08 -> receding re-plans
  (every knot, from the first contact; 2 sweeps; schedule and its persistence variant) = `mpc()` (dev: T s1 0.023 with
  re-plans every 2 knots). Robot-tracking ILC makes the pushers worse (guarded, 1 pass kept).
- Polish S3AP (s3_polish.sh = vplf_e1.sh recipe V14 --from-us, GPU 7481677, base law) PushBox2d from S3A: **8/8 solved,
  2/8 robust** (s0 0.0091 66 s incl. compile, others 0.3-9 s).
- Backbone references, dt/2 robustness measured here (s3_fine.py on the stored plans): PushBox2d GN2W6 s0-5 + S3BB s6-7
  (backbone from scratch, run here) 8/8 solved, 2/8 robust; PushSphere2d GN2W6 8/8, 8/8 robust; PushT2dHard TW6 7/8, 0/8
  robust (dt/2 finals 0.02-2.5).
- S3A fingers (FingersSphere2dRandomizedHard s0-7): 0/8, finals 0.035-0.19 (rest ~0.29); plans = two distal-link pinch held
  to the end, plan goal 0.007-0.07 (s3 best), rollouts 0.035-0.19. Polish S3AP from these controls: 2/8 (s2 0.0073, s3
  0.0027) = backbone from scratch S3BB 2/8 (s2, s3; 1 robust).
- Polish S3AP PushT2dHard from S3A: **7/8 solved (s2 miss 0.37), 1/8 robust (s6)**; backbone TW6 7/8 (s7 miss), 0 robust.
- S3B (+ mpc(): receding re-plans every knot from the first contact, 2 sweeps, schedule + persistence variant, on the 3
  best transferred candidates; ACCEPT_APPROX 0.3):
  | task | solved | robust | finals | wall med |
  |---|---|---|---|---|
  | PushSphere2d | 8/8 | 8/8 | 0.0012-0.0039 | 28 s |
  | PushBox2d | 0/8 | 0 | s2 0.0107, s3 0.0133, s6 0.0148, s7 0.053, others 0.11-0.40 | 102 s |
  | PushT2dHard | 0/8 | 0 | s1 0.0112, s0 0.37, others 1.2-3.6 / no plan (s5, s6) | 232 s |
  | Fingers | 0/8 | 0 | 0.039-0.21 (re-plans never improve: every re-plan from a rollout state is worse) | 772 s |
  T failures: most NLPs stop at the iteration cap with plan goal ~0 but residual 0.4-1.8 (> ACCEPT_APPROX 0.3), so they
  never reach the transfer. Dev (T s0, s5, box s0): ACCEPT_APPROX 1.0 lets them through and mpc() repairs part of it
  (T s0 0.37 -> 0.048, T s5 none -> 0.17, box s0 0.40 -> 0.14); continuation re-solves (RESOLVE) do not reduce the
  residual (left off). Settings now ACCEPT_APPROX 1.0, MPC_SWEEPS 3 -> S3C (all pusher tasks rerun).
- Polish S3BP PushBox2d from S3B: 8/8 again.
- Polish S3BP from S3B: PushBox2d 8/8 (4 robust), PushT2dHard **8/8** (1 robust), fingers 2/8 (1 robust).
- S3C = final settings (ACCEPT_APPROX 1.0, MPC_SWEEPS 3; everything else as S3B), all 4 tasks rerun:
  | task | solved | robust | finals | wall med / seed (CPU, 1 core) |
  |---|---|---|---|---|
  | PushSphere2d | 8/8 | 8/8 | 0.0012-0.0039 | 27 s |
  | PushBox2d | 1/8 (s2 0.0084) | 0 | s3 0.0133, s4 0.0129, s6 0.0151, s7 0.053, s5 0.070, s0 0.14, s1 0.19 | 115 s |
  | PushT2dHard | 0/8 | 0 | s1 0.0112, s0 0.048, s5 0.077, s6 0.10, s2 0.14, s3 0.16, s7 0.50, s4 3.6 | 590 s |
  | Fingers | 0/8 | 0 | identical to S3B (0.039-0.21) | 936 s |
  Rejected on the near misses (box s3, s4, s6, T s1): W_GOAL 1e4 (worse: 0.13 / 0.030 / 0.014), U_MARGIN 0.02 (worse /
  noise: 0.13 / 0.016 / 0.032). Near misses are time-limited pushes (box still moving at the horizon, pusher at the
  control bound) or a residual offset the re-plans do not remove.
- Polish S3CP from S3C (base law, GPU): PushBox2d **8/8, 3 robust** (s2, s3, s7); PushT2dHard **8/8, 1 robust** (s2);
  fingers: see below.
- Hook check (S3HK_A = scripts/auto_s3hk snapshot with the hooks, S3HK_B = scripts/auto_s3pre snapshot with the two hook
  lines removed, same moment, AUTO_BATCH=0, bench.sh arguments): every ROW and SUMMARY identical apart from timing
  fields (s3_hookchk.sh; comparison drops *_s / wall). Note: a first attempt compared against the 09:04 backups and
  failed with the integrator's 10:12 abstract.py row-counter assertion in the stale copy - not a hook effect; redone with
  simultaneous snapshots.
- Fingers S3C -> S3CP polish: 2/8 (s2 0.0057, s3 0.0023), 1 robust (s3) - the same seeds the backbone solves.

## Final table (2026-12-02 11:20; s3_table.py S3C S3CP; base law; robust = also < 0.01 at dt/2)
| task s0-7 | automated stages (S3C) | + backbone polish (S3CP; per seed: automated if solved, else polish) | backbone alone |
|---|---|---|---|
| PushSphere2d | **8/8, 8 robust** (27 s/seed) | 8/8, 8 robust | 8/8, 8 robust (GN2W6) |
| PushBox2d | 1/8, 0 robust (115 s/seed; 4 seeds 0.013-0.015) | **8/8**, 2 robust (polish alone on all 8: 8/8, 3 robust) | 8/8, 2 robust (GN2W6 s0-5 + S3BB s6-7) |
| PushT2dHard | 0/8 (590 s/seed; s1 0.011, s0 0.048) | **8/8**, 1 robust | 7/8, 0 robust (TW6) |
| FingersSphere2dRandomizedHard | 0/8 (936 s/seed; 0.039-0.21) | 2/8, 1 robust | 2/8, 1 robust (S3BB, today's code) |
Polish wall (H100, after compile): box 0.3-29 s, T 1.5-66 s, fingers 1-300 s. Rows: results/auto/bench.jsonl labels S3A,
S3B, S3C (automated), S3CP (polish summaries, appended); polish logs / plans: results/auto/s3pol/.

## What still fails and why
- PushT2dHard automated: for large initial yaw (s2-s4, s7) the single-pusher frictionless NLP rarely converges (iteration
  cap with balance residual 0.4-1.8; plans that need several face switches); the receding re-plans repair the
  model / simulator gap when a plan exists (s1 1.08 -> 0.011, s0 2.4 -> 0.048) but stop short of 0.01.
- PushBox2d automated: near misses 0.013-0.015 are time-limited (box still moving at the horizon with the pusher at its
  control bound) or keep a small offset; s0 / s1 (0.14 / 0.19) have no plan that rotates the box enough.
- Fingers: the reach table is computed with the ball at its start pose and the regions are body-fixed, so the schedules
  are one two-distal-link pinch held to the end (no regrasp); the pinch rotates the ball only part way (plan goal 0.007-
  0.07) and re-plans from rollout states always get worse (grasp state in the rollout differs from the stick model).
  Needed: reach / switching evaluated along the object path (rotating objects), and regrasp schedules.
- All open-loop solutions are fragile at dt/2 on the box / T (as the backbone's).

## Incidents
- 09:5x: `pkill -f "venv/bin/python -$"` on the login node (meant for my own stdin test script) - could have hit other
  stdin python processes of the same user on that node; none of the batch runs use that form.
- CPU use: c16 (7481682) and, for dev runs / dt/2 checks / S3C, c15 (7481681), <= 8 processes on each.
