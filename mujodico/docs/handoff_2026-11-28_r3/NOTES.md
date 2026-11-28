# Round 3 (2026-11-28, from 15:35): mechanisms behind the remaining stack / Allegro failures, and fixes

Starting point: handoff_2026-11-28_fixes/NOTES.md (round-2 conclusions).  Analysis scripts used for sections 1-3 are in
scripts/analysis/ (copied from the session scratchpad); all of them only read stored plans and do true-law (or surrogate)
rollouts on CPU.  Run from the repo root with `.venv/bin/python mujodico/docs/handoff_2026-11-28_r3/scripts/analysis/<x>.py`.

## 1. Allegro: the solver's pinch already holds the bar; a servo dead zone hides the lift (conversion / transients)
Stored ABSR plans (mass ramp x100 -> x10 -> true; 8/20 solved at T, all transient):
- s4 (solved at T): thumb + ff + mf + rf at ~0 mm from k ~21 to the end, but the bar stays on the table until k 63.  The wrist-z
  TARGET is 42-47 mm BELOW the blocked wrist for those 40 steps (kp 400 N/m, gravity-compensated -> a 17-19 N press on a 0.1 kg
  bar).  The "lift" is a one-step target spike to 206 mm at k 69; holding the last command afterwards drops the bar (z 0.2 mm).
- Counterfactual (`cf2_allegro.py`): replay the plan to k = 30 (or 50), then raise the wrist target from the ACTUAL wrist height
  +100 mm over 10-25 steps with the plan's own finger commands, hold 20 steps: bar lifts 79-84 mm and STAYS (true law).
  Same from s6 k30 (0.030 held), s18 k27-37 (an unsolved seed: 0.030-0.038 held, bar +82-95 mm).  So a held solution is one simple
  move away from the plans; the grasp is fine.  (A stronger squeeze, finger servo error x4-x8, makes it worse: the bar squirts.)
- The surrogate agrees (`cf4_local.py`): from the true pinch state the same slow lift holds at every smoothing level
  (sigma 1e-3..1: +78.6 mm then 84.4 mm held).  Not a model problem.  (Open-loop surrogate rollouts from x0 diverge early -- the
  bar rolls 180 deg and sinks onto its flipped support spheres, z -21.9 mm, a task-model artifact -- so only local tests are valid.)
- Plateau (`plateau.py`, s4, end-game removed): J(plan + delta on the wrist-z target from k 30) = 73.03, 73.09, 73.21, 73.36,
  73.44, 73.35, 72.94 for delta = 0, 5, 10, 20, 30, 40, 50 mm, then 72.5 (70 mm), 52.0 (100 mm), 27.2 (150 mm).  Flat / slightly
  uphill for 50 mm: a local method cannot see the lift; only the terminal cost (40 x Q) finds the one-step spike.
- Pressing is general (`press.py`, servo force kp (u + q0 - q) per 10-step window): ABSR failures s2 / s12 press 5-12 N for the
  whole horizon; the non-heavy baseline ABa presses 2-6 N; the heavy-bar stage amplifies it (pressing a 10 kg bar is free).
  Cube plans (FHS lift, KSHR stack) press < 5 N except short windows.
- Mechanism: position-servo targets inside an obstacle are a flat direction of the cost (the target hides a press force, not
  a state change).  Fix A (general, opt-in): servo-force deadband in the stage cost (scripts/slack_patch.py, SLACK_W > 0):
  SLACK_W * sum_j relu(|kp_j (u_j + q0_j - q_j) - kv_j qdot_j| - SLACK_F)^2 on SLACK_ACT (default the wrist translations).
  Steady motion costs nothing (damping term); a static press beyond SLACK_F does.  Unit-checked against a hand computation.

## 2. Allegro discovery: most failures never pinch
ABSR misses (13 of 20): 8 (s0, 1, 2, 3, 7, 12, 13, 19) have NO step with thumb and a finger both < 2 mm; the bar moves 0-8 mm;
fingers touch the bar for 35-71 steps; the thumb ends 6-96 mm away (mostly 10-30).  s18 pinches for 36 steps (missed conversion,
section 1); s11 / s14 / s17 pinch late and briefly (not rescuable by the slow lift).
- `thumb_reach.py` (no-pinch misses s0, 2, 3, 7, 12, 19; final state and k_end - 20): the thumb CAN reach the bar from where the
  plan leaves the wrist in 5/6 (min thumb-bar gap over 3000 random thumb configurations -8.3..+2.2 mm; s3 5-11 mm), while the actual
  thumb sits 11-37 mm away with command == actual (not blocked, not pressing): it simply never closes.  With the mass ramp the wrist
  placement problem of the 11-27 diagnosis (ABa: wrist 36-60 mm short, thumb out of reach) is gone; the residual is the LAST
  contact of the grasp, which earns nothing until the pinch is complete.
- Mechanism (acquisition ratio a_i = ip_mu / (R_ii range_i^2), the barrier's contact attraction vs. the effort of moving actuator
  i across its range): wrist z 0.73, wrist x/y 0.16, finger bases 0.11, thumb 0.015-0.078 (tha1 0.015).  The far-field attraction
  is paid for by the cheapest DOFs (wrist), which brings the near-side fingers in; the thumb is 5-50x more expensive per unit of
  attraction and stays put -- the Allegro analog of the cube jaw collapse, with the opposite sign.  The old E-A1 effort floor was
  "falsified" on ABa only because the thumb was out of reach there; ramp + floor has never been run.
  Fix B (existing flag, discovery-only): `--effort-amin 0.3 --effort-act 18,19,20,21` (thumb R x a_i / 0.3 = x0.05-0.26 in the
  first exploration only; true R from the hand-off).  Fix A (slack) may also help (a 10 N press with mu = 1 locks the hand).

## 3. Stack: the push basin, and a sticky-support discovery model
- `sticky_premise.py`: the stored KSHR push plans (s0-5) replayed with the table friction mu = 2 / 5 / 20 (priority 1): A no
  longer slides, it TUMBLES (max tilt 92-180 deg) and travels 2-160 mm; metric 1.8-5.6 instead of 0.28-0.38 (start 6.26).
  With mu >= 1 a push at mid-height tips a cube instead of sliding it, so the push basin becomes much shallower in that model,
  while a grasp-and-carry plan is unaffected (A in the air).  ICE_MU cannot be used with PLAN_MODEL (support_patch replaces the
  model, dropping ice_patch's change) -> registered planning models scripts/r3_tasks.py:
  GripperCubeStackSymHM03Sticky{2,5}, GripperCubeCarryM03HSticky{2,5} (M03 + table mu, priority 1; judge untouched).
- Grasped stack G2SHR (3/10 held): `stack_end.py` on the misses: in every miss A hits B and shoves it ("B moved" is the largest
  term: s1 0.159, s4 0.087, s7 0.051, s2 0.010, s8 0.007); A's bottom never rises more than 0.7-11 mm above B's top (s1, s4, s7)
  and ends 31-60 mm off centre.  Plan at sigma_min == true there (s1 0.248 vs 0.253, s7 0.063 vs 0.063, s8 0.011 vs 0.011): a
  true local minimum (A caught on B's edge), not a model mismatch.
- `clearance.py` (negative): adding a wrist-z bump of 1-5 cm over the transit (back to the plan for the last 8 / 14 steps) makes
  every miss worse (0.12-5.7, B shoved 12-101 mm): the misses are not an open-loop clearance fix away; the landing is tuned.

## 4. Runs (results/cpu, results/gpu; queues + pull workers scripts/cpu_worker.sbatch, gpu_worker.sbatch)
| arm | what | baseline |
|---|---|---|
| KSS5 / KSS2 | KSHR (stack, sym held goal, robot-rest hold, light-cube recipe) with the stage-1 planning model M03 + table mu 5 / 2 | KSHR 0/9 (all push) |
| CSS5 | CPJMRH (held carry, light-cube recipe) with M03 + table mu 5 | CPJMRH 0/10 |
| ABSRS / ABSRS10 | ABSR (Allegro mass ramp) + slack deadband W 1e-3 / 1e-2, F 3 N, wrist translation | ABSR s0-9 5/10 at T, all transient |
| ABRRS | ABRR (ramp + robot-rest hold + held selection) + slack W 1e-3 | ABRR s0-9 1/10 held |
| ABSRE / ABSRSE / ABRRSE | ABSR / ABSRS / ABRRS + thumb effort floor (fix B) | as above |
| CS_KSS5 / CS_CSS5 / CS_KSS2 | first-exploration CENSUS (STOP_FIRST) of the sticky arms: does the hand-off straddle / grasp instead of push? | light-cube census: stack straddle-ever 1/10, hand-off PUSH / NONE |

Code changes (all opt-in; backup results/plfv_dump_pre_slack.py.bak): plfv_dump.py imports r3_tasks (registers classes only)
and applies slack_patch when SLACK_W > 0.

## Log
- 16:00 queues written (15 CPU lines, 6 GPU lines); 4 CPU workers (-c 12, 4 slots) + 2 GPU workers submitted.
- 16:10 OPS: Slurm cannot launch new steps (new batch jobs sit RUNNING without executing `hostname`; srun / ssh to any node hang,
  also for the healthy fx2 jobs; --export=NONE -> "user env retrieval failed").  Already-running steps are fine.  All r3 jobs
  cancelled; background probe (trivial 2-min job every 10 min) watches for recovery.
- 16:15 local fallback on the 16-core / 32 GB interactive allocation: it is SHARED with other sessions' jobs (robo/*, tap_sos_jax,
  r8a_*), at 28 / 34 GB; the carry census and the Allegro CPU run (9.7 GB) were OOM-killed.  Only CS_KSS5 (s0-9, sequential,
  ~75 min / seed on the loaded node) runs locally (results/local).  Do not add processes there.
- 16:35 repurposed the live fx2 round-2 pull slots (no srun needed): cpu2/queue.txt now holds 10 one-seed census lines
  (CS_KSS5 s1-5, CS_CSS5 s1-3, CS_KSS2 s0-1, RESDIR results/cpu); they start as the running KHSHR lines finish (slices end ~18:41).
- 16:55 GPU queue staged (10 lines: ABSRE, ABSRS, ABSRSE, ABRRS, ABRRSE x s0-4 / s5-9); submit scripts/gpu_worker.sbatch once
  Slurm launches again; CPU full-run queue (KSS5 / KSS2 / CSS5) staged in results/cpu/queue.txt for scripts/cpu_worker.sbatch.
