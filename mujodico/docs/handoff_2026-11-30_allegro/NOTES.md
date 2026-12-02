# Allegro tool tasks, autonomous session 2026-11-30 01:30-09:30 (user away)

Goal (user): a reasonably fast, general recipe that gets the Allegro tool tasks (or simpler versions with simpler geometry)
working reliably; eliminate physics-engine hacks and unintended solutions from the results; stay compatible with the PLF-V
backbone.  Previous state: handoff_2026-11-29_tools/NOTES.md (ABRFS transfer test, VGUARD, held-tool task <Tool>TH).
Speed rules: handoff_2026-11-30_speed/HANDOFF_SPEED.md (GPU, all seeds in one process via SEEDS, EXPORT_PATCHED=1, fast.sh quick).

## Setup
- scripts/tool_fast.sh: fast.sh-compatible wrapper (<range> <label>; TASK env) = ABRRS line + heavy-tool ramp of TASK,
  VGUARD=1 default, node-local XLA cache; FEFF=1 -> ABRFS.  scripts/launch.sh <job> <name> <env + fast.sh args>: detached
  srun --overlap step in a held allocation.  Results: results/gpu/{g.jsonl, logs/, plans/, launches.txt}.
- GPUs (sleep-held): 7421649 coe-gpu H100 80 GB, 6 cores; 7421650 pace-gpu V100 16 GB, 8 cores.  The cluster is full (coe-grade
  submit limit hit; few free GPU slots with cores).  CPU queue of the 11-29 session emptied (saved: handoff_2026-11-29_tools/
  results/gpu/queue_saved_0300.txt), its CPU jobs cancelled.

## Log
- 01:30 substep_replay.py (true law at dt/2, dt/4, controls held): TFS BrushSweepH s2 "solve" 0.0043 at dt (brush launched at
  160 m/s) -> 1.48 at dt/2 AND dt/4 (brush <= 0.7 m/s).  The ejection is a TIME-DISCRETIZATION ARTIFACT of the true law at
  dt 0.04.  (rest of the replay table running)
- 01:39 wave 1 (quick, FEFF=1, VGUARD): BSG = AllegroBarLiftH s40-49 + smoothing (SMOOTH_KAPPA 0.01, SMOOTH_OV 10, VMAX 0.5):
  does the extended recipe still solve the bar (PACE ABFS0 on these seeds = reference)?  H0 = held-tool tasks ScrewdriverTH,
  SpatulaFlipTH, BrushSweepTH s0-7.
- 01:50 substep replay of ALL kinds of plans (results in the table below, true law, controls held):
  | plan | dt | dt/2 | dt/4 |
  | lift solves (screwdriver s4, spatula s2, brush s3) | 0.0004 / 0.0000 / 0.0008 | 0.13 / 0.70 / 0.62 | 0.09 / 0.67 / 0.86 |
  | full tasks (brush s2 TRS, pen s1, spatula s2) | 0.0004 / 0.011 / 0.0019 | 1.48 / 0.19 / 0.10 | 1.60 / 0.19 / 1.67 |
  | ejections (screwdriver s1/s2, brush s2) | 0.02 / 0.45 / 0.004 | 2.47 / 2.47 / 1.48 | 2.47 / 2.47 / 1.48 |
  | bar CTRL solves s55 / s61 / s53 | 0.0002 / 0.0000 / 0.0000 | 0.0067 / 1.10 / 0.078 | 0.017 / 1.10 / 1.38 |
  => NOTHING found so far is converged in time: every solve, genuine-looking ones included, depends on dt = 0.04.
  Not the contact stiffness: REFSAFE clamps the solref time constant to 2 dt (0.08 at dt 0.04 -> 4x / 16x stiffer at dt/2, /4),
  but pinning it to 0.08 at every dt (FIX_TC) gives the same numbers.  Robot servo paths agree to ~1.5 mm / 0.03 rad between dt
  and dt/2; the OBJECT dynamics differ (bar s61: lifted 70 vs 58 mm at k50, dropped at k~55 in both, re-grasped only at dt; at
  dt/2 it ends 7 mm BELOW the table).  At 0.5 m/s a finger moves 2 cm per step, more than the handle radius.
  Also: the bar touches the table only through 4 support spheres (not in table_contacts.ADD) -> sinks once rotated.
- 02:05 V100 (pace-gpu): XLA "No candidates could be compiled" (autotune) -> run_dump.sh got opt-in XLA_EXTRA (backup
  results/run_dump_pre_xlaextra.sh.bak); SpatulaFlipTH relaunched with --xla_gpu_autotune_level=0.  BrushSweepTH not relaunched.
- 02:10 scripts/clean_tasks.py: AllegroCBarLift<40|20>, AllegroCBarPush<40|20> (+H, +HHeavy100/10): bar = capsule colliding
  with the table plane (no support spheres), dt as a parameter, push target (puck) touchable only by the bar, held-bar end
  condition on Push.  Registered via tool_tasks.py (guarded import).  scripts/witness_dt.py running (witness convergence in dt).
- 02:15 witness_dt (scripted witnesses of the ORIGINAL tool tasks, rebuilt at each dt): bar 0.0001/0.0000/0.0000, screwdriver
  0.0000/0.0004/0.0002, hammer 0.0001/0.0001/0.0000, pen 0.0000/0.0072/0.0382, brush 0.0003 x3, spatula 0.0011/0.0005/0.0002,
  eraser 0.0000/0.0053/0.0122 (dt / dt/2 / dt/4).  The TASKS are feasible under converged physics; only the optimizer's plans are
  fragile.  clean_dt.py: clean witnesses built at 0.04 replayed at 0.02 lose <= 0.002; built at 0.02 replayed at 0.01 <= 0.004.
  => dt 0.04 is adequate for firm grasps; the optimizer exploits marginal / artifact behaviour.
- 02:20 JUDGE_FINE=n in lfddp_v_dump_rs.py (backup results/lfddp_v_dump_rs_pre_judgefine.py.bak): every true-law candidate key =
  max(coarse key, key of the open-loop rollout of its controls at dt/n), in true_eval, true_one/true_both (line search, cycles,
  LPEC acceptance) and the reported result; rows: judge_fine, fine_goal.  Planning unchanged.
- 02:20 killed H0 ScrewdriverTH (slot for the clean family).  Launched CL_J: AllegroCBarLift40H s0-9, ABRFS + VGUARD + JUDGE_FINE=2.
- Side finding: the solver builds its models for the FIRST seed and update() swaps only x0 / goal / costs.  Seed-dependent
  geometry in the MODEL is silently seed 0's for every later seed (affected: 11-25 GripperCubeRaisedLift's pedestal; the 11-29
  platform/shelf tasks are fine: B's position is state).  Seed variation must live in the state.
- 02:12 V100 unusable (CUDA 13 ptxas has no CC 7.0: segfault).  Released 7421650.  Requested ice-gpu H100 via pace-grade (7422268).
- 02:25 ABFS0 (PACE, AllegroBarLiftH s40-71) bar SOLVES replayed at dt/2 (results/abfs0_dt2.txt): only 2/17 still < 0.01 (s46 0.0033,
  s53 0.0080); near s56 0.010, s55 0.018, s42 0.033; the other 12 fall to 0.06-4.4.  The recipe's "17/32" is ~2/32 ROBUST.
  The optimizer's grasps are marginal: they hold only under the exact coarse dynamics.
- 02:30 GRIP MARGIN (clean_tasks.py ...Mu05: all non-table friction x0.5 in PLANNING models only; judge keeps mu 1).  Arms on
  AllegroCBarLift40H s0-9 (quick, ABRFS, VGUARD): CL_J = + JUDGE_FINE=2 | CL_N = no fine judge (control, replayed at dt/2 offline)
  | CL_M = + JUDGE_FINE=2 + margin (PLAN_MODEL/RAMP_MODEL/PLAN_MODEL_REST = ...Mu05).  CP_J = AllegroCBarPush40H s0-9 + JUDGE_FINE=2.
  GPUs: 7421649 (coe-grade H100), 7422268 (ice-gpu H100 pace-grade, 7 h), 7422276 (coe-ice, 1:45 h).
- 02:45 What separates the 5 dt/2-robust ABFS0 bar solves from the 12 fragile ones?  NOT squeeze: mean finger servo |force| over
  the last 10 steps 1.9 (robust-ish) vs 2.5 (fragile).  Every plan spins the bar 5-8 rad/s during the grasp (the most robust, s46,
  2.3 rad/s); the worst drop and re-catch it (12-13 falling steps: s48, s60, s61).  => fragility = DYNAMIC object motion (rolling,
  drop-regrasp) whose outcome depends on exact contact timing, not a weak final grip.
- 02:45 smooth_patch.py: opt-in SMOOTH_AW (hinge on free-body ANGULAR speed above SMOOTH_WMAX rad/s; backup
  results/smooth_patch_pre_aw.py.bak).  CL_S = AllegroCBarLift40H s0-9 + JUDGE_FINE=2 + SMOOTH_OV 10 (VMAX 0.5) + SMOOTH_AW 0.2
  (WMAX 2): "quasi-static object motion".
- 03:00 BSG (bar + robot smoothness SMOOTH_KAPPA 0.01 + object-speed hinge) 0/7 on s40-46 vs ABFS0 3/7 there (s42, s46 [robust], s47..). Robot joint-velocity smoothing kills Allegro discovery (misses ~0.61 = hand never reaches); dropped.  Killed BSG to free the CPU-starved H100 slot.
- 03:05 CL_N s0, s1 and CL_J s0 = do-nothing (0.6385) on the clean bar, but ABRFS on the OLD bar solved 8/10 of s0-9 (11-29 local, full mode).  Launched OB_J = old AllegroBarLiftH s0-9 in the identical lane (quick, GPU, VGUARD, JUDGE_FINE=2) to separate bar-table contact vs lane.
- 02:50 clean lift (AllegroCBarLift40H, quick, ABRFS + VGUARD) s0-5: CL_N 1 solve (s4 0.0029 in 39 s; dt/2 0.0092, dt/4 0.16) + s5
  0.017 | CL_J (fine judge) 0/5 (s4 0.108) | CL_M (fine + margin) 0/5 (s0 0.054) | CL_S (fine + quasi-static) 0/4.  Most misses =
  do-nothing (0.6385: no approach; every cycle starts and ends at the do-nothing incumbent).  ABRFS on the OLD bar solved 5/6 of
  s0-5 (11-29 local, full mode).  Robot-bar contact pairs are identical (palm x2 + 4 tips); only bar-table support differs
  (capsule-plane vs 4 spheres).  OB_J (old bar, same lane) pending to separate task change vs lane.
  CP_J clean push s0 0.275 (start 0.89, fine 0.274, itercap).  Speed: after compile, ~40-200 s per seed on an H100.
- 03:00 CL_M finished 0/10 (s0 0.054, s5 0.068).  Launched OB_N (old bar, quick lane, no fine judge) on 7422276.
- 03:10 CL_J finished 0/10.  Added AllegroBBar* (backstop bar: old 4 support spheres protruding 1 mm + capsule-table contact; witness 0.0001).  Launched BB_N (quick, no fine judge) on 7421649.
- 03:15 CL_S finished 0/10 (s7 0.10).  Launched BB_J (backstop bar + JUDGE_FINE=2) on 7422268.
- 03:25 JUDGE_FINE_LAM (opt-in, default 1 = max): key = coarse + LAM relu(fine - coarse).  LAM < 1 lets fragile progress move the incumbent (search continues from it) while 'solved' (< 0.01) still needs the fine gap < 0.01/LAM.
- 03:35 CP_J (clean push + fine) finished 0/10 (best s5 0.024; others 0.16-0.85).  OB_J s0-4: 0/5 (s0 0.047, s3 0.045) vs ABRFS workstation 4/5 -> the drop is NOT the clean bar.  Launched OB_L (old bar + JUDGE_FINE=2 + LAM 0.5) on 7422268.
- 03:50 OB_N (old bar, quick, no fine judge) 6/10 (s0, 2, 3, 5, 7, 9; ABRFS workstation 8/10 full mode): the quick GPU lane is fine.
  dt/2 replay of its solves: s2 0.0042 (robust), s3 0.023, s5 0.021, s0 0.65; BB_N s0 0.014.  ~1/4 robust, 2 near.
  OB_J (old bar + strict fine judge) 0/9 with near misses s0 0.047, s3 0.045, s6 0.021 -- several at ITER_CAP: the fine key slows
  convergence (cap calibrated without it).  BB_N 1/2.  CL_N 2/10 -> the clean bar's capsule-only table support hurts discovery.
  Launched OB_J2 = OB_J with ITER_CAP 2500 (7421649); OB_L (LAM 0.5) running on 7422268.
- 04:00 CP_J s5 push (row 0.024, CPU replay 0.0019): INTENDED behaviour -- bar grasped from k10 (6-12 fingertip contacts), carried,
  puck pushed 96 -> 177 mm (goal 176) by the bar, bar held at 63 mm (goal 65).  BB_J s0 0.035 (at the cap).
- 04:00 new GPU 7423209 (ice-gpu H100, pace-grade).  Candidate recipe R2 = ABRFS + VGUARD + JUDGE_FINE=2 + LAM 0.5 + ITER_CAP 2000
  on the backstop bar: BBL_R2 (lift) and BBP_R2 (push), s0-9.
- 04:15 BB_N (backstop bar, no fine judge) 6/9 so far (s0, 3, 4, 5, 7, 8; s6 0.015): discovery as good as the old bar.  BB_J (strict
  fine judge) 0/6 (s0 0.035, s1 0.016, s4 0.055 at the cap) -> killed.  Launched BB_RF = ROBUSTIFY stage: restart from the BB_N plan
  (--from-us) with JUDGE_FINE=2 (strict), ITER_CAP 1500, on s0, 3-8.  Two-stage recipe = discover on coarse dynamics, then certify /
  polish under the fine judge (a monotone single-trajectory continuation, like the 11-29 P2 restart).
- 04:30 FINE JUDGE IN THE SEARCH HURTS, every variant: OB_J 0/10, OB_J2 (cap 2500) 0/3 (s0 0.087, s2 0.041), OB_L (LAM 0.5) s0 ok
  only under the lenient key (fine 0.014), s2 0.016/0.028, s3 0.032/0.061 -- while plain search (OB_N) solves s2 ROBUSTLY (dt/2
  0.0042) and s3 (0.023).  The fine key changes the search path for the worse.  => design: SEARCH on the coarse law, then
  CERTIFY / POLISH under the fine judge (BB_RF running).  Killed OB_J2, OB_L, BBL_R2, BBP_R2.
- 04:30 launched: BBP_N (backstop push, plain, s0-9), BBL_N2 (backstop lift, plain, s10-29 = confirmation + robustify input),
  SDL_N / SPL_N (original screwdriver / spatula LIFT tasks, plain, s0-9: does the recipe generalize to the tool shapes).
- 04:15 BB_RF launch at 03:44 failed (XFLAGS with a space split by launch.sh's env $*).  tool_fast.sh: FROM_US=<pattern> -> --from-us.  Relaunched BB_RF on BBN s0, 3-8, 11, 12, 15.
- 04:40 BB_RF (robustify restart) is MONOTONE and helps: the from-us start keys under the fine HELD judge are s0 0.231, s3 0.807 (the
  final-state dt/2 replays said 0.014 / 0.023 -- the held metric with robot-at-rest over the last 6 states is much stricter); after
  RF s0 0.026, s3 0.240.  robust_table.py now scores N-arm plans with the judge's exact held fine key (held_fine).
  The plain-search "robust" counts in robust_table_0440.txt (final-state replay) are therefore optimistic.
- 04:40 BBL_N2 (backstop lift, plain, s10-29) so far: s11, 12, 15, 18?, 19, 22, 23, 24, 25 solved (coarse).  SDL_N (original
  screwdriver lift) s0 SOLVED 0.0082 (11-29 recipe: do-nothing), s1 miss, s2 0.59.  SPL_N s0 miss.  BBP_N (backstop push) s0 0.024.
- 04:50 Fine held key decomposed (metric part | robot-rest part, max over last 6 states): BBN s0 0.091 | 0.140; BBN s3 0.411 | 0.396;
  after RF: s0 0.015 | 0.011 (0.026), s4 0.023 | 0.047.  At dt the robot is at rest at the end; at dt/2 it MOVES: the plans end
  with command jumps that the coarse integrator absorbs within a step (another coarse-dt artifact).  RF removes most of both
  parts; a longer polish (round 2, full mode with LPEC, ITER_CAP 3000) planned from the RF plans.
- SDL_N (original screwdriver lift) s0, s4 SOLVED of s0-4; SPL_N (spatula lift) s1 SOLVED of s0-3.  BBL_N2 s28 0.012, s26 0.039.
- 05:00 BBL_N2 done.  Launched BB_RF2b = stronger polish (fast.sh full: LPEC on, ITER_CAP 2500, strict fine judge) from BBN plans on the s10-29 solves: 11,12,15,17,18,19,22,23,24,25
- 05:10 JUDGE_FINE_ROBOT=0 (opt-in): fine key = held TASK metric only (no robot-at-rest selection term; the success metric never had it).  robust_table OBJ_ONLY=1 scores the same.
- 05:20 OBJECT-ONLY robustness (task metric held over the last 6 states, replayed at dt/2; results/robust_table_objonly.txt): 0 of the
  30 coarse solves pass (BBN 17/30, OBN 6/10, SDLN 4/8, SPLN 1/6; fine held 0.03-36).  At dt/2 the hand SHAKES in the final steps
  (robot-rest term 0.0005 coarse vs 0.14 fine on BBN s0): the plans' last commands jump and the coarse integrator (servo time
  constant 0.1 s = 2.5 steps at dt 0.04) hides it.  BB_RF polish 0/9 (best s0 0.026) -> killed.
  => plan at a step that resolves the servo: dt 0.02 (5 steps per time constant; witnesses transfer 0.02 -> 0.01).  Added
  AllegroBBarLift20/Push20 (+H, Heavy).  Launched BB20_N (lift) on 7421649 and BBP20_N (push) on 7422268, plain search,
  ITER_CAP 2000/2200; robustness scored offline at dt 0.01.
- BBP_N (backstop push, dt 0.04) s2 SOLVED 0.0081; SDLN 4/9; SPLN 1/7.
- 05:35 BB_RF2b (full mode, LPEC on) s11 0.0544 = identical to BB_RF s11: LPEC adds nothing to the polish.  Killed.
- 05:40 SDL_N final 5/10 coarse (11-29 recipe: 1/5), SPL_N 1/9.  Launched BB20_Nb (dt 0.02 lift, s10-19) on 7423209.
- 05:55 BBP_N (backstop push dt 0.04) final 4/10 coarse (s2, 4, 7, 8; s0 0.024).  Added dt-0.02 tool lifts (AllegroScrewdriver/SpatulaFlip/BrushSweepLift20H).  Launched SDL20_N on 7421649.
- 06:05 BBP20N (dt 0.02 push) s2 SOLVED 0.0048 but replayed at dt 0.01: 0.297 (object-only held) / 0.331 (strict).  Even a dt-0.02 plan
  is not robust to halving dt, while scripted witnesses transfer at every dt => the optimizer finds MARGINAL solutions (least effort,
  exact timing) at any resolution; refining dt only moves the knife-edge.  Next principled lever: a MARGIN in the planning model.
  Killed BB20_Nb.  Launched BB_M = backstop lift, plain search, ALL planning models at friction x0.5 (Heavy100Mu05 / Heavy10Mu05 /
  REST Mu05), s0-9; robustness scored offline at dt/2.
- 06:20 closed_loop.py (TVLQR around the plan from jax jacobians of the dt-0.04 true law, task Q/R, executed at dt/2): BBN s0, s4,
  s11 CLOSED-LOOP held 0.64-0.67 (bar never lifted) vs open-loop 0.09-0.23 -> linear feedback from the non-smooth contact
  linearization does not rescue the plans (one simple controller; not conclusive).
- BB20N s10 (dt 0.02 lift) 0.0101; BBP20N (dt 0.02 push) s2, s3 SOLVED (s2 replayed at 0.01: 0.30).
- (real clock ~05:35; earlier note stamps ran ~1 h ahead) GIF dt vs dt/2 of BBN s11 look identical (bar held in both).  Decomposed:
  at dt/2 the POSE part is 0.006 (dz -7.8 mm) and the at-rest VELOCITY part 0.22 (bar vibrating in the grasp at |v| 1.4); BBN s0
  pose 0.012 / vel 0.079; SDLN s9 really sags (dz -46 mm).  Finger servos are fine (zeta ~1.2, wn*dt ~1), so the vibration is
  contact-side.  => robustness reported at two levels: POSE-robust (pose part of the task metric held over the last 6 states at
  dt/2 < 0.01; robust_table POS_ONLY=1) and REST-robust (OBJ_ONLY=1, incl. velocities).
  POSE-robust (results/robust_table_posonly.txt): BBN 3/30 (+6 within 0.04), OBN 1-2/10, SDLN 0/10 (3 at 0.011-0.028), SPLN 1/10,
  BBPN 0/10 (1 near), BB20N (dt 0.02) 1/2 so far (s0 0.001), BBP20N (dt 0.02) 1/5 (s2 0.005; s3 0.023, s4 0.019).
  dt-0.02 push coarse: 4/6 (s2-5) vs 4/10 at dt 0.04.
- ~05:50 BBP20N (dt 0.02 push) final 7/10 coarse (s2-5, 7-9) vs BBPN (dt 0.04) 4/10.  BB20N 3/5 so far.  BBM s0 0.014, s2 SOLVED, s1 miss.  Launched the dt-0.02 confirmation: BBP20_N2 + BB20_N2 (s10-19) on 7422268.
- ~06:05 BBM (grip margin x0.5, plain search) 1/5 (s2; s0 0.014, s3 0.067, s4 0.087) vs BBN 4/5 on s0-4 -> margin hurts discovery; killed.  BB20N (dt 0.02 lift) 6/8.  SDL20N s0 SOLVED.  Launched SPL20_N (dt 0.02 spatula lift, s0-9) on 7423209.
- ~06:25 dt-0.02 POSE-robust at dt 0.01 (results/robust_dt02.txt): BB20N 3/6 solves (s0, 5, 7; vs dt-0.04 BBN 3/17), BBP20N 3/7 (s2, 8,
  9; + s3 0.023, s4 0.019; vs BBPN 0/5), SDL20N 1/2.  REST-robust still 0 (objects vibrate in the grasp at the finer step); pinning
  the contact time constant to the planning dt's 0.04 (FIX_TC) makes REST worse (BB20N s0 3.3), so the vibration is not a
  stiffness artifact.  BB20N final 7/10 coarse (s0, 2, 4-7, 9; s8 0.014).  SDL20N s0, s1, s3 SOLVED (s1 = do-nothing in every
  dt-0.04 run).
- ~06:50 SDL20N final 4/10 coarse (s0, 1, 3, 7; SDLN dt 0.04: 5/10).  BBP20N confirmation s10-16: 5/7.  Launched BRL20_N (dt 0.02 brush lift) on 7421649.
- ~07:10 BBP20N confirmation s10-19 7/10 -> dt-0.02 push 14/20 coarse.  Added AllegroPenBoardT20 / BrushSweepT20 (+H, Heavy): original USE tasks + held tool, dt 0.02 (H 300).  Launched PEN20_N (s0-5) on 7422268.
- ~07:20 POSE-robust at dt 0.01 (results/pose_bbp20_sdl20.txt): BBP20N (dt 0.02 push) 14/20 coarse, 7/20 POSE-ROBUST (s2, 8, 9, 11, 13, 18, 19; + s3, s4 ~0.02) vs BBPN (dt 0.04) 0/10; SDL20N (dt 0.02 screwdriver lift) 4/10 coarse, 3/10 POSE-ROBUST (s1, 3, 7) vs SDLN 0/10.  ~half of the dt-0.02 solves survive halving dt with the object in place.
- (real clock 06:35; note stamps above ran up to ~1.5 h ahead) BB20N final 13/20 coarse, 7/20 POSE-robust (s0, 5, 7, 9, 12, 17, 18)
  vs BBN 3/30.  SPL20N 5/9 so far (s0, 4, 6, 7, 8) vs SPLN 2/10.  GIFs r_*20_* (dt-0.02 plan at dt and at dt/2).
- 06:40 JUDGE_FINE_POSE=1 (opt-in): fine key = POSE part of the task metric only (the at-rest velocities vibrate at the finer step,
  see above).  Launched the pose-targeted polish: BB20_RF (from BB20N plans, s2, 4, 8, 10, 11, 15, 16, 19) and BBP20_RF (from BBP20N,
  s3, 4, 5, 7, 10, 12, 16), JUDGE_FINE=2 + JUDGE_FINE_POSE=1, ITER_CAP 1500.
- 06:50 SPL20N final 5/10 coarse (s0, 4, 6, 7, 8) vs SPLN 2/10.  BRL20N s0 0.024.  Launched BRT20_N (original brush SWEEP + held brush, dt 0.02, s0-5) on 7423209.
- 07:00-09:00 (final): BB20RF pose polish converted lift s4 (pose 0.234 -> 0.0004), s10 (1.35 -> 0.0095), s11 (0.24 -> 0.0028); s15 0.017,
  s19 0.033, s2/s8/s16 no.  => dt-0.02 lift POSE-robust 10/20.  BBP20RF converted push s4, s7, s10 (s3 0.012, s5 coarse 0.021); =>
  dt-0.02 push POSE-robust 10/20.  SPL20N pose-robust 2/10 (+2 near) vs SPLN 1/10.  BRL20N (brush lift, dt 0.02) 1/10 coarse (s7,
  pose-robust).  PEN20N (original pen task + held pen, dt 0.02, H 300) s4 SOLVED 0.0079 = genuine held-tool use (>= 2 hand
  segments on the pen 290/301 steps, pins 9.5-11.6 of 12 mm, pen held 64 mm up, max 1.6 m/s), not pose-robust; s5 0.066; others
  0.27-0.47.  BRT20N (brush sweep + held brush) 0/6 (1.0-1.6).  GPU holds released 09:05.
