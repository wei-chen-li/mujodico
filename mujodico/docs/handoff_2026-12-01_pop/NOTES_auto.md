# Run log for HANDOFF_general_pipeline.md (2026-12-02, unattended)

## W1 GPU LP in plan.py
- plan.py: LP_SOLVER=ipm (default) -> lp_ipm.solve_decomposed_ipm, HiGHS per-stage decomposition as fallback on any error.
- Check (H100 7474999, scripts/auto/check_ipm.py): GripperCubeLift s40 max |a_ipm - a_highs| = 0.0093, s41 0.0065 (gate
  <= 0.01: pass). Time: s40 141 s first call (structure + compile), s41 30.5 s, repeats 0 s (solution cache). Gate "< 10 s
  per seed" not met per call; batching (solve_many) for the benchmarks. s41 LP slack 3.92 (as HiGHS: infeasible stages).

## W2 environment contacts as scheduled modes (abstract.py, auto_e2e.py)
- abstract.solve(env=dict(on, slide)): support on -> gap 0, force in cone, stick (no displacement) or slide (friction
  opposes displacement); off -> gap >= 0, no force. No complementarity left. env schedule (auto_e2e.env_schedules) from the
  nominal path geometry: on where the support gap <= 1 mm, switch knot jittered by +1, slide where the support point moves.
- Static grasp check (abstract.static_grasp): single-knot exact check, object at start: reach, rigid, clearance, environment,
  assigned slots touching with normal within acos(0.7) of the region normal, AND forces in friction cones balancing gravity
  (force + torque). Cube s40: rejects 60-74 of 64-256 sampled grasps (the LP-prior samples are mostly unholdable).
- Cube s40 with the check: abstract plans reach the goal (goal err 0.000, residual scaled torque 0.002-0.03) at the
  1000-iteration cap; accepted below scaled violation 1e-2 (setting ACCEPT_VIOL). Transfer failed: IK error up to 9 mm and
  the simulated slots 30-60 mm off the plan during the approach (large fast wrist reorientations; wrist rotation servos gain
  10). Fix (generic, least effort): base-rotation smoothness, reorientation cost W_BROT 0.1, rotation speed limit 1 rad/s.
- Allegro pen lift s0: abstract model builds automatically (base palm; 6 wrist joints above, 16 finger joints below; 4
  fingertip slots; 2 supports; reach boxes ~19 x 10 x 10 cm); static check passes 23/64 sampled grasps (17 s).
## W8 LP vs POP (running): LP plans (rnd_sa1m_Y) through KSEED with robust selection, to compare with KSR_auto_Y (POP).
- **W8 LP vs POP prior** (hand-written planar models, identical sampler / rounding / KSEED transfer with robust selection):
  | task | prior | solved | robust | plans transferring | median best final |
  |---|---|---|---|---|---|
  | GripperCubeLift s40-79 | POP (moments, KSR_auto_Y) | 40/40 | 36 | 212/320 | 0.0004 |
  | GripperCubeLift s40-79 | LP (SA-1, KSR_sa1m_Y) | 40/40 | 29 | 99/313 | 0.0004 |
  | AllegroBBarLift20H s0-19 (earlier, xfer_allegro track+ILC) | POP | 20/20 | 20 | 64/80 | - |
  | AllegroBBarLift20H s0-19 (earlier) | LP | 20/20 | 20 | 80/80 | - |
  Same solve rate and goal accuracy; on the cube the POP prior gives more robust seeds and twice as many transferable plans,
  on the Allegro bar the LP does slightly better. Prior cost: LP ~0.04-0.6 s CPU per seed (planar), POP ~15-35 s GPU.

## W3 / W4 first batch (W3A, W4A; arrival rule off, 3 ILC passes)
| task | solved | finals | abstract model | note |
|---|---|---|---|---|
| GripperCubeLift s40-47 | 0/8 | 0.638-2.39 | 1-3 accepted per seed | 40-253 of 256 sampled grasps not holdable; cube knocked on approach |
| AllegroPenBoardLift20 s0-3 | 0/4 | 0.033-0.040 | all converge, IK error ~0 | pen pushed sideways on approach |
| AllegroScrewdriverLift20H s0-3 | 0/4 | 0.021, 0.152, 0.73, 0.97 | half converge | |
| AllegroSpatulaFlipLift20 s0-3 | 0/4 | 0.184-0.742 | mostly Infeasible_Problem | |
| AllegroBrushSweepLift20 s0-3 | 0/4 | 0.301-2.17 | mostly converge | |
- Pen trace (s3): plan and IK exact, but the weak finger servos (gain 1) lag 10-58 mm; the middle finger touches early and
  pushes the pen 6 cm at 0.2-0.6 s. Servo lag is an execution property: re-enabled the generic arrival rule (hold object
  motion until the planned contacts are made, <= 0.8 s) and 5 tracking-ILC passes (MAX_DELAY / ILC_PASSES settings). Rerun
  W4B (Allegro lifts) and W3B (cube).
## W5 setup
- Free bodies with goal = start are planned as static environment (rule; cube B); object-level nominal path by A* over
  the body position with orientation interpolated (objpath.py), straight when free; abstract-model goal term now uses the
  goal orientation when the task weights it (was: any rotation penalized).

## 2026-12-02 03:00-03:45: W4B regression, pen polish, cube diagnosis, W6 gate
- **W4B (arrival rule 0.8 s + 5 ILC passes): worse everywhere.** Pen finals 4.1-29.4 (pen thrown), brush 0.64-7.0,
  screwdriver 1.3. The ILC shifts the path by the final error and diverges once the grasp slips; the arrival rule squeezes
  a stationary object. Reverted to the W4A settings (AUTO_DELAY 0, AUTO_ILC 3) as the defaults. W3B cube: 0/8, as W3A.
- **Pen, full pipeline incl. step 9 (backbone polish, honest law, from the W4A transfer controls): 4/4 solved
  (0.0001-0.0016), 3/4 robust at dt/2** (s2 fails at dt/2, 2.89). Backbone alone on this task (dt-0.02, NOTES_geo): 0/10.
  Polish wall time 36-582 s per seed (H100). Screwdriver / brush / spatula polish running (g6).
- **Cube diagnosis (s40, NLP converged, IK error <= 1 mm):** the jaws reach the cube at t 1.35 s, but the plan's wrist is
  tilted (wry 0.25-0.36 rad, wrz drifting) so only one pad per jaw touches, grip actuator force ~0.3 N, and the gripper rises
  while the cube stays (pad-cube gap grows 0 -> 60 mm). The geometric squeeze (SQ_GEO, contact target inside the surface)
  matters: 2 mm -> final 0.64, 6 mm -> 0.36, 12 mm -> 0.51 (one seed). SQ_GEO is now an env setting; W3C = cube s40-47 with
  SQ_GEO 0.006 (if adopted it is rerun on the Allegro tasks per the one-settings rule).
- **W5A stack s0-7:** finals 2-8 (the moved cube is knocked off / thrown): same gripper-transfer failure as the cube lift;
  several abstract solves converge (balance violations ~0) but do not transfer.
- **W6:** the abstract stages do not model joint-chain objects (slide/hinge DOFs with damping) or velocity actuators, which
  is what all old 2D tasks are; extending them is the design in the summary (generalized balance per DOF, planar LP) and was
  not built tonight. The pipeline's final stage on those tasks is the backbone from rest, so the regression check run is the
  backbone gate (GN2, base law, today's code incl. the patches in the import path): label GN2W6 on a new GPU job (g7).
- **W7A** (AllegroSpatulaFlipT20H, AllegroPenBoardT20H s0-3) launched on c12; brush sweep next.
- **W5A stack s0-7 final: 0/8.** 3 seeds with an accepted abstract plan (finals 1.96, 3.67, 8.32: B knocked / A thrown in
  transfer); 5 seeds with no accepted plan after 4 candidates (24-246 sampled grasps not holdable; NLP restoration /
  max-iter with B as static environment). W7A brush sweep launched on c11.
- **Screwdriver (Lift20H s0-3) after polish: 2/4 solved (s1 0.0035, s3 0.0063), 1/4 robust at dt/2** (s3 fails at dt/2).
  The two misses are the seeds whose transfer left the screwdriver untouched (W4A finals 0.97, 0.73); polish from those stays
  at rest (0.64). The polish solves the seeds whose transfer got close (0.021, 0.15). Backbone-only reference (NOTES_geo): 1/20.
- **W7A pen write (AllegroPenBoardT20H s0-3): 0/4 before polish, finals 0.275-0.276 (rest 0.466).** Abstract plans
  converge to the goal pose (goal error ~1e-6, IK ~0) with the board as environment (pen-board contact scheduled only at the
  start), so the plan reaches the final pen pose but does not model the writing stroke; transfer gets part way. Polish queued (g6).
  Rest metrics for reference: pen write 0.466, spatula flip 2.04, brush sweep 1.75.
- **W7A brush sweep (BrushSweepT20H s0-3): 0/4, finals 1.63-1.73 (rest 1.75).** The scene finds one cost-weighted free
  body (the brush); the abstract plans converge on the brush path, but the transfer barely changes the metric. Spatula flip
  (partial): s2 1.83, s3 2.04 (rest 2.04): two moving bodies (spatula, toast); the toast must be moved through the spatula
  (tool -> object chain), which the plan does not reach. Expected tool-chain failures (plan section 6: reported, not
  special-cased); polish not attempted on these (finals at rest).
- Spatula flip s0-3 final: 0/4, finals 1.83, 1.84, 1.83, 2.04 (rest 2.04).
- **W6 old-task gate GN2W6 (backbone, base law, today's code): 114/114** (pen 2/2, FingersHardLong 24/24, Fingers 24/24,
  PushSphere2d 10/10, cube 2/2, PushSphere2dHard 10/10, AllegroBallTableHard 10/10, PushMultiSphere2d 6/6, PushBox2d 6/6,
  PushSquareKnobTable 20/20) = stored GN2. PushT2dHard s0-7 submitted separately (not in the gate).

## 2026-12-02 ~03:30-04:20: cube transfer root causes and three generic settings (rerun everywhere as W3D/W4D/W5D)
Traces on cube s42 / s43 (AUTO_TRACE, per-axis pad error vs plan):
1. **Stick tolerance drift:** env-stick and contact-stick allowed 2 mm per knot, so the plan slid / yawed the cube ~8 mm
   on the table before the lift (real cube does not move) and the second pad of each jaw ended 20 mm off the real cube.
   STICK 0.002 -> 0.0002 (setting).
2. **Between-knot penetration:** clearance was enforced at knots only; jaws closing while descending swept the pad across
   the cube's top corner and the gripper landed 25 mm high, on the edge. Added **swept clearance**: for every slot segment
   that is not in contact at both ends, no penetration at 1/4, 1/2, 3/4 of the segment (object pose interpolated) -
   standard continuous-collision constraint, model-derived, all tasks (ABS_SWEPT=1 default).
3. **Squeeze depth:** SQ_GEO 0.002 -> 0.006 (contact targets inside the surface).
Effect on cube (one candidate per seed, before polish): s40 0.063, s42 0.055, s43 0.067 (was 0.36-0.97, never lifted);
s47 no feasible plan (swept infeasible with its sampled grasp). The cube is now grasped and lifted; remaining error is a
z overshoot (0.114 vs plan 0.090) - candidates for the backbone polish. Tracking-ILC passes 0/1/3 similar, 6 worse.
All three are global settings: reruns W3D (cube s40-47), W4D (pen, screwdriver s0-7; brush, spatula s0-3), W5D (stack s0-7).

### W4A (old settings) + polish, totals (honest law; robust = also < 0.01 at dt/2)
| task | seeds | transfer solved | after polish solved | robust |
|---|---|---|---|---|
| pen lift (PenBoardLift20) | 0-7 | 0/8 (0.033-0.045) | 7/8 (s4 0.0124) | 6/8 (s2 fails at dt/2) |
| screwdriver (Lift20H) | 0-7 | 0/8 | 3/8 (s1, s3, s5) | 2/8 (s3 fails at dt/2) |
| brush lift (BrushSweepLift20) | 0-3 | 0/4 | 0/4 (best 0.067) | 0 |
| spatula lift (SpatulaFlipLift20) | 0-3 | 0/4 | 0/4 (best 0.015, 0.14) | 0 |
| pen write (PenBoardT20H) | 0-3 | 0/4 (0.275) | 0/4 (0.056-0.12) | 0 |
Polish never rescues a seed whose transfer left the object at rest (finals ~0.64); it rescues near-misses.
- Note (PACE): node atl1-1-03-011-18-0 (g9): nvidia-smi sees the H100 but JAX cannot init CUDA; cancelled, excluded on the replacement (g10).
- **W4D pen lift (new settings) s0-7: 7/8 solved, 7/8 robust at dt/2 directly from the automated pipeline (no polish)**;
  finals 0.0028-0.0079, s1 0.0101 (polish queued). W4A (old settings): 0/8 before polish.
  s1 after polish: 0.0020, robust (0.0019 at dt/2) -> **pen lift full pipeline 8/8 solved, 8/8 robust.**
- **W3D cube s40-47 (new settings), before polish: 0/8 solved but 5/8 lift near the goal** (s46 0.033, s42 0.055, s40 0.063,
  s43 0.067, s45 0.067); s41 0.34, s44 0.69, s47 1.41 (no feasible plan with its grasp). W3A/W3B/W3C: none lifted.
- **W4D screwdriver s0-7, before polish:** s3 0.0057 solved (not robust at dt/2), s2 0.0135, s6 0.0151, s4 0.037, s1 0.063,
  s0 4.29, s7 nan (sim blow-up), s5 no accepted plan (4 candidates, NLP never converged). W4A: 0/8 before polish. **W4D brush s0-3:** s3 0.056, others at rest 0.64. **W4D spatula
  s0-3:** s1 0.086, others ~0.64. Polish queued for the near-misses (g6).
- W4D spatula s0-3 final: s1 0.086, s0 0.64, s2 0.82, s3 0.65 (0/4 before polish; polish on s1).
- **W5D stack s0-7 (new settings): 0/8.** s0 5.15, s3 2.66 (A thrown); 6/8 no accepted plan - abstract NLP hits the 1000
  iteration cap on almost every candidate (best s1 candidate max violation 0.016 vs accept 0.01). Test W5E: same with
  AUTO_NLP_ITERS=3000 on s1, s2, s5, s6 (c11).
- W4D brush polish: 0/4 (s3 0.056 -> 0.027, s1 0.17, s0/s2 at rest).
- **W3D cube + polish (honest law): 4/8 solved (s40 0.0082, s41 0.0069, s43 0.0090, s46 0.0032), 0/8 robust** at dt/2
  (19.2, 0.69, 0.016, 0.050; checked with both the fine_alg and pace_tasks.fine_tc dt/2 variants - same). First
  end-to-end automated cube solves (W3A-C: 0/8; earlier polish from non-lifting controls CUBE2: 0/8). Fragility at dt/2
  matches the earlier honest-law polish solves (liftstack memory: all 8 fragile); the polish tunes to dt.
- **W4D screwdriver + polish: 3/8 solved (s3 0.0057, s4 0.0029, s6 0.0010), 2/8 robust (s4, s6; s3 0.0104 at dt/2)**;
  s1 0.040, s2 0.026 after polish. Same totals as W4A (3/8, 2/8) with different seeds (s5 solved under W4A, no plan under W4D).
- W4D spatula s1 polish: 0.086 -> 0.032 (miss). **W4D spatula total 0/4.**

## ~04:50-05:10 guarded final-position correction (setting AUTO_FPOS=2, default) -> reruns W3E / W4E
After the first rollout, if the judge's metric is not solved: shift the planned object path and every slot core by the
final object error, ramped from 0 at the first contact knot to full at the last knot (|corr| <= 0.05 m), redo IK and the
rollout, keep it only if the metric improves (<= 2 passes). Generic feedback on rollouts; cannot make a final worse.
Cube test (try 2): s40 0.063 -> 0.020, s42 0.055 -> 0.029, s43 0.067 -> 0.030 (still > 0.01; polish next).
Also fixed: the in-pipeline dt/2 check now uses pace_tasks.fine_tc for tasks without a DT attribute (gripper).
- **W6 PushT2dHard s0-7 (backbone, V14 flags + gate EXTRA): 7/8** (s7 miss 0.678); stored V14 on the same seeds: 7/8 (s4
  miss). Same count, different missing seed -> no regression in count. With the gate 114/114, the old tasks are unchanged.
- **W4E pen lift s0-7 (all settings incl. FPOS): 8/8 solved, 8/8 robust, no polish** (finals 0.0028-0.0067; wall 4.5-9 min/seed CPU). s1 solved by the final-position correction (0.0101 -> 0.0033).
- **W3E cube s40-47 (with FPOS), before polish: 0/8 solved; s40 0.020, s45 0.021, s42 0.029, s43 0.030, s46 0.033, s41 0.037**,
  s44 0.69, s47 1.41. Polish queued on g10 (s40-43, 45, 46).
- **W4E screwdriver (with FPOS), before polish:** s3 0.0034, s4 0.0035, s6 0.0023 solved + robust; s2 0.0050 solved, not
  robust; s1 0.048, s0 4.30, s7 nan; s5 no plan. Screwdriver W4E: 4/8 solved, 3/8 robust before polish. **W4E spatula lift:** s1 0.0084 solved (not robust), others at rest.
  W4E brush unchanged (s3 0.056).
- W4E spatula final: 1/4 solved (s1 0.0084), 0 robust; s0 0.64, s2 0.82, s3 0.65.
- **W3E cube + polish: 4/8 solved (s42 0.0092, s43 0.0082, s45 0.0068, s46 0.0032), 1/8 robust (s42: 0.0087 at dt/2)**; s40 0.0116, s41 0.0217 misses. First robust automated cube solve.
- **W5E stack (3000 NLP iterations) s1, s2, s5, s6: 0/4 accepted plans** (more restoration failures instead of max-iter; 37-50 min/seed). The iteration cap is not the blocker; setting stays 1000.
- Stack diagnosis (time-boxed): required rotation of A 1.2-1.9 rad (orientation weighted); rotation bounds and speed limits
  allow it (base rot range +-2.1-3.1 rad, object rot limit 3 rad/s). Best s1 candidate is near-feasible (max violation
  0.016) and converges slowly; the 2 accepted stack plans throw A in transfer. Both the NLP and the transfer are open.
- W4E screwdriver s1 polish: 0.0045, robust (0.0036 at dt/2) -> **screwdriver s0-7 full pipeline 5/8 solved, 4/8 robust.**
- **W4E pen lift s0-19: 20/20 solved, 20/20 robust, automated pipeline only (no polish).** Hand-written pipeline: 20/20 · 20; backbone 0/10.
- W4E brush s3 polish: 0.056 -> 0.027 (miss). **Brush lift 0/4 final.**
- **W4E screwdriver s8-19 (no polish): 2/12 solved (s13 0.0095 not robust, s17 0.0044 robust)**; near misses s9 0.027, s10 0.044, s14 0.023, s16 0.054, s18 0.034, s19 0.012 (polish queued, g10); s8 10.2, s11 4.2, s12 1.9, s15 10.2 thrown. s0-19 automated only: 6/20 solved, 4/20 robust.
- W3E cube s48-55 (no polish): 0/8; s53 0.018, s50 0.055, s55 0.062, s48 0.083, s49 0.12, s52 0.65, s54 0.71, s51 1.00. Polish queued for s48, 49, 50, 53, 55 (g6).
- W4E screwdriver s8-19 polish: 6/6 solved, 5 robust (s10 0.0141 at dt/2). **Screwdriver s0-19 full pipeline: 13/20 solved, 10/20 robust** (automated only 6/20, 4/20; backbone 1/20; hand-written 20/20 · 20).
- W3E cube s48-55 polish: s50 0.0084 (robust, 0.0096 at dt/2), s53 0.0083 (0.68 at dt/2); s48 0.083, s49 0.050, s55 0.055 miss. **Cube s40-55 full pipeline: 6/16 solved, 2/16 robust** (automated only 0/16).
- **Brush s0 diagnosis (trace, FPOS off):** plan IK error 0, but before the lift the simulated fingertips are 16-64 mm off
  their planned positions (servo lag on the Allegro fingers); slot 1 touches the brush a knot early and slots 2-4 make
  contact at other points of the handle (thumb 64 mm from its planned point); the brush is pushed 6 cm in x during the lift
  and dropped. The palm capsules are excluded from brush contact in the model (not the cause). Added a generic but inert
  feature: robot collision geoms welded to the base that can touch the object get clearance constraints in the abstract
  model (ABS_BODY=1); none qualify on the gripper / Allegro lift tasks, so results are unchanged. Open: finger tracking
  (the pen tolerates it; the brush / spatula handles do not) - candidates: capsule fingertips modelled as segments (the plan
  treats each 21 mm capsule tip as a 12 mm sphere at its centre), slower approach knots, or tracking ILC per finger chain.
- **Servo-speed knot retiming in the transfer (AUTO_PACE_E2E=1, plan.knot_times; label PCE): rejected.** Brush s0-3
  unchanged (0.64 x3, 0.057); spatula 0/4 (s1 0.0084 -> 0.22; s0 0.64 -> 0.14, s2 0.82 -> 0.11); pen s0-3 2/4, 0 robust
  (was 4/4 robust; s2 1.02, s3 0.66); cube s40 0.70 (was 0.020), s42 0.032 (0.029), s43 0.059 (0.030), s46 0.11 (0.033). Default stays off.
- **Interleaving (step 7) implemented, AUTO_INTERLEAVE (setting under test; label ILV):** after each abstract solve, if the
  solved object path left the nominal one by > 5 mm, it becomes the nominal path, environment schedules are re-derived from
  it and the model is re-solved warm-started (<= 2 rounds; keep the round with better acceptance / violation).
  Cube s40-47: **s42 0.0061 solved AND robust with no polish (first automated cube solve without polish)**; s40 0.022,
  s43 0.030 same; but s41 0.69, s45 0.64, s46 0.66 no longer lift (were 0.02-0.04). Brush s0-3: no gain (s3 0.056 -> 0.66).
  Mixed: the re-solved plans differ (and are what transfer uses); keeping the round chosen by NLP violation, not by rollout,
  loses good plans. Not adopted as default; a version that transfers every round and keeps the best rollout is the obvious
  next test.
  Spatula s0-3 (ILV v1): **s1 0.0007 solved and robust** (W4E: 0.0084, not robust); s0, s2, s3 at rest (0.64-0.65). First robust automated spatula solve.
  Stack s1-7 (ILV v1): **abstract plans now accepted on 6/7 seeds (W5D: 2/8)** - interleaving fixes the stack NLP - but all
  6 throw A in transfer (finals 2.7-9.9); s1 still no plan; s0 pending. The stack bottleneck is now the transfer.
- ILV2 (every interleaving round transferred, best rollout kept): pen s0-3 4/4 robust (no regression); spatula s1 0.0007
  robust; cube s42 0.0061 robust but s41/s45/s46 still at rest - bug: interleaving rounds counted toward the `--top` limit
  of accepted plans, so later candidates were never tried. Fixed (count round-0 plans only) -> ILV3 cube rerun.
- Stack transfer trace (s3, try 1) produced no accepted plan to trace (6 solves at max-iter); stack transfer left open.
- **ILV3 cube s40-47 (interleaving, every round transferred, round-0 count fixed): >= W3E on every seed** - s42 0.0061
  solved + robust (W3E 0.029), s46 0.026 (0.033), others identical (s44 pending). **Adopted: AUTO_INTERLEAVE=2 default.**
  By construction round 0 (the W3E plan) is still transferred, so a seed can only improve given the same candidates; cost
  is up to 3x NLP + transfer time per candidate. Runs with interleaving: cube s40-47, spatula s0-3, pen s0-3 (4/4 robust),
  brush s0-3 (v1); other tasks / seeds not rerun (by construction not worse).
- Fix: an interleaving round whose re-derived schedule leaves a knot with no support and no contact made CasADi reject a constant balance constraint (cube s44 crash); such a round now ends interleaving for that plan.
- **ILV3 screwdriver s0-19 (interleaving default, no polish): 9/20 solved, 6/20 robust** (s5 0.64, at rest); before interleaving 6/20, 4/20. GIFs auto2_*.gif added to the page (v14); LP-vs-POP note relabelled as hand-coded pipeline.
- FF0 test (AUTO_FF=0, no interleave/FPOS) cube s40/43/46: 0.74 / 0.093 / 0.69 vs feed-forward on 0.020 / 0.030 / 0.033 -> the feed-forward is needed; the z overshoot is not caused by it.

## 2026-12-02 ~09:15- S8 candidate sharding (bench_shard.sh, merge_shards.py, auto_e2e --shard i/n)
- Each seed split over n processes by statically feasible candidate rank; merge applies the sequential stop rule (ntry,
  top round-0 accepted plans) in rank order. Pen s0 / s1 sharded x4 vs sequential: same finals (0.003655 / 0.0018). Wall
  unchanged on these easy seeds (the sequential run stops after the first candidate; shards duplicate it and the static
  checks, ~3.5x CPU). Use only for hard seeds / tasks that try several candidates (stack, failing screwdriver seeds).

## ~09:40 S5 stack: root cause = sliding nominal path; work-based object path (objpath.py, OBJPATH_COST=work default)
- Replay of the accepted ILV stack plan (s3, trace_us.py): A is grasped at 0.8 s and DRAGGED on the table (z 0.025-0.036)
  toward B, never lifted; the gripper then runs into B. Cause: objpath's A* treated resting contact as free and minimized
  length, so the nominal path slid A along the table and climbed onto B at the end; env schedules then planned sliding.
- Fix (generic, physical): A* edge cost = mechanical work per unit m g = rise max(dz, 0) + mu x horizontal travel while a
  support is touching (gap < 1 mm) + 0.01 x length (tie-break); shortcut accepted only if its work is not higher;
  straight line kept only when it slides nothing. Stack s3 / s0 path now lifts to z 0.085 and sets A down on B; cube / pen
  lifts unchanged (straight up). Memoized collision checks: 40-51 s per stack seed. Rerun W5F (stack s0-7, sharded x2).
- FF0 / sharding / RB results above and below.
- W5F stack (work-based path, interleaving, sharded x2): still 0/8 (s0 0.14 best). The new path is used (A* lifts over B),
  but nearly every abstract solve stops at the 1000-iteration cap with balance F ~0.85 mg and fn_min violated: knots where
  neither support nor grasp can carry A (robot / environment schedule mismatch) - open. The single accepted plan (s3) is
  6 cm short of the goal (accepted on violation < 1e-2) and is thrown in transfer.
- S2 delivered batch_xfer.py (see NOTES_S2.md): static checks + transfer 4.4-8.3x faster, identical results. Its tip on
  tag(): opti.ng costs ~9 ms per call -> replaced by a row counter (Opti canon_expr row count; asserted equal to opti.ng
  before each solve): cube s40 identical solves, NLP 73.8 -> 59.9 s and 25.6 -> 13.1 s.
- LP prefill (lp_prior_worker on g13, 2026-12-02 ~10:20): 67 priors written, 72 already cached, 1 failed (cube s71, KKT 4e-2 -> HiGHS fallback in auto_e2e); 220 s for all (cube 24 new seeds 82 s incl. compile; Allegro / stack 20-40 s).

## ~10:10 integration: S2 batching default (AUTO_BATCH=1), bounding-radius clearance default (ABS_RBOUND=1)
- AUTO_BATCH=1 (batch_xfer: pool static checks with the serial decision rule, deferred batched transfers with FastIK,
  sim_true_light): pen s3 0.0027926 robust (= ILV2), cube s42 0.0061298 robust (= ILV3); wall 693 -> 626 s, 1066 -> 913 s
  on shared nodes (the abstract NLP dominates).
- ABS_RBOUND=1 (non-contact slots clear by the geom bounding radius; gripper pads unchanged by construction), RB test s0-3:
  pen 4/4 robust (=), screwdriver 2 solved / 1 robust (=), spatula s1 0.0061 robust (=), s2 0.64 -> 0.084, s0 0.64 -> 0.185,
  brush s3 0.056 -> 0.0105; no regression -> default.
- S2's suspected regression (pen s3 failing, cube s41 rejecting all candidates) came from its default args (--cand 32);
  with the bench args pen s3 = 0.0028 and cube s41 passes static checks.

## ~10:50 stack: initial guess followed the nominal path in position only -> rotation-following initial guess (AUTO_ROTINIT=1 default)
- The stack needs A turned 1.2-1.9 rad (orientation weighted); the abstract model's initial guess left the object
  orientation at the start and the base unrotated, so IPOPT had to find the rotation with the pads stuck (fn_min
  violations -4.8 mg = flipped contact normals). New: OR initialized from the nominal path's orientation, and after the
  grasp knot the base turns rigidly with the object about its position (pads fixed in the base frame).
- ROT test: pen s0-3 4/4 robust (=); cube s40 0.020 (=), s41 0.037 -> 0.022, s42 0.0058 robust (=), s43 0.030 (=);
  stack s0-7 (s1 pending): NLP now converges on some candidates (1-5 Solve_Succeeded per seed, before ~0); finals s3 2.66
  -> 0.096, s4 5.69 -> 0.95, s2 7.51 -> 3.64, s6 6.91 -> 4.57, s7 7.07 -> 5.79, s0 0.14 -> 0.185, s5 = ; 0 solved yet.
- Stack s3 replay (ROT): A grasped 0.8 s, lifted over B and placed at (-0.075, -0.070, 0.075) vs goal (-0.080, -0.073, 0.075) - a near miss (0.096). Polish of s0, s3, s4 launched (g12).
- Stack polish: fpjmr.sh hard-codes PLAN_MODEL=GripperCubeLiftM03 (cube-lift planning model); for the stack the polish now
  plans on the task's own model (pol_geo.sh passes $POL_EXTRA; polish of ROT s0, s3, s4 with PLAN_MODEL=GripperCubeStack).
  The cube keeps its established recipe (M03).
- Stack ROT s1: 0.587 (was no plan).
- Stack polish (own planning model) ROT s0 0.185 -> 0.029, s3 0.096 (=), s4 0.95 -> 0.27: 0/3. Stack s3 decomposition:
  position error < 1 mm, orientation error 16.8 deg = the whole metric (Q weights the quaternion).
- **Final-pose correction now also corrects orientation when the task's cost weights it** (auto_e2e.corr_pose / next_corr /
  corr_ok, used by transfer() and batch_xfer; corr = [dp, rotvec], ramped from the first contact knot, the grasp rotates
  rigidly with the object; |rot| <= 0.6 rad; guarded as before). Test FPR: stack s0, s3; cube s40, 41, 43; pen s1.

## ~11:20 S1 (batched ALPAS) report (NOTES_S1.md) and expand
- Gate (abstract-model wall, solved/robust): cube s40-47 4.1x (1/1 = 1/1); pen s0-7 3.7x (8/8 = 8/8; 2.3x with ALPAS
  prewarm counted -> fails the 3x bar); screwdriver s0-7 5.0x (4/3 -> 4/4). ALPAS needs Gauss-Newton on the automatic
  model (exact Hessian diverges); it stalls on the cube (thin reach boxes) -> the cube runs on cold IPOPT; ALPAS-only plans
  transfer worse (pen 3/8) -> the IPOPT finetune is needed. S1 pinned nominal paths / RBOUND to the older settings and does
  not port objR0 (rotation-following init, now default) -> not yet merged into auto_e2e.
- Biggest cheap win: CasADi expand=True (MX -> SX) ~3x faster IPOPT iterations (pen 8/8 robust 3.4x alone). Added as
  ABS_EXPAND (trajectory NLP only; static check stays MX: S2 saw expand flip one decision). Test EXP: pen s0-3, cube s40-43,
  screwdriver s2, 3, 4, 6.

## ~11:40 user-approved items: (1) prior picks points/timings (S9 agent), (2) early infeasibility stop, (3) ALPAS merge (S1
## resumed), (4) plan-vs-execution gap. More GPUs: g14 (coe-ice) + g19 A100, g20/g21 H100, g22 H200, g23 H100 (pace-grade).
- (2) ABS_STALL (abstract.py _StallStop, IPOPT iteration_callback): stop when the max constraint violation has not halved
  over the last 100 iterations (after 150) while > 0.05 (5x the acceptance tolerance); returns the last iterate
  (User_Requested_Stop) and the usual acceptance rule applies. Test STL: stack s0-3 (sharded), cube s40-43.
- (4) Robot links: in every task only the contact slots can touch the objects (gripper: 4 collision geoms = the pads;
  Allegro: 4 tip slots + 4 second tip geoms + 2 palm capsules, none of the non-slots can touch an object; the palm cannot
  touch the table either); the IK already keeps the robot geoms that can touch the environment (second tip geoms) clear.
  So link collisions are not a source of the plan / execution gap here. Capsule tips: plan clearance by the bounding
  radius (default) + IK targets on the capsule segment (closest point). Remaining Allegro gap = finger tracking (tips
  16-64 mm off before the lift on the brush).
- (3) ABS_EXPAND test EXP (pen s0-3, cube s40-43, screwdriver s2,3,4,6) running; S1 merging the hybrid behind AUTO_SOLVER.
- **FPR (final-pose correction with orientation): rejected, default off (AUTO_FPOS_ROT=0).** Cube s40 0.020 -> 0.032,
  s41 0.022 -> 0.070, s43 0.030 -> 0.029; stack s3 0.096 -> 0.26 (the joint pos+rot corrections end at 0.26-0.31 on the
  best plan), s0 0.185 (=). Pen s1 unchanged (robust). The executed rotation does not follow the commanded one 1:1 and
  the joint step loses position-only improvements. Stack s3's remaining 17 deg stays open.

## ~11:55 S3 report (old 2D tasks through the automated stages; NOTES_S3.md, scripts/auto/chain.py)
- chain.py: joint-chain objects (non-actuated slide / hinge with Q weight), symbolic FK, planar detection, reach by IK +
  RRT-connect travel times, per-knot DOF-balance LP (damping x nominal velocity + inertia), phase sampler, joint-space
  mode-fixed CasADi NLP with actuator law (velocity servo u = v + tau / kv), transfer = planned u + 1 guarded ILC + MPC-style
  re-plans from rollout states. Hooks: scene.load_task imports extra_tasks; auto_e2e dispatches chain tasks (A/B identical on
  cube s40-41, pen s0-1).
- Results s0-7, base law (automated only | + backbone polish | backbone alone):
  PushSphere2d 8/8 (8 robust, 27 s/seed) | 8/8 | 8/8; PushBox2d 1/8 | 8/8 (2-3 robust) | 8/8 (2); PushT2dHard 0/8 (s1 0.011)
  | 8/8 (1) | 7/8 (0); FingersSphere2dRandomizedHard 0/8 | 2/8 (1) | 2/8 (1).
- Open: T-push large-yaw seeds need face switches; open-loop model/sim gap; box near misses time-limited; fingers have no
  regrasp schedules (reach computed at the start pose only).
- Incident reported by S3: a `pkill -f "venv/bin/python -$"` on the login node could have killed another stdin python process.
- EXP / STL were launched while AUTO_FPOS_ROT defaulted to 1 (contaminated). EXP: pen s0-3 4/4 robust; screwdriver s2
  0.092 (was 0.005), s6 0.87 (was 0.0023), s3 0.010 robust, s4 0.0047 robust; cube s40 0.032 (= FPR). STL (150 / 100 /
  0.05): cube = ROT; stack wall 450-495 s vs ~1500 s (3x) but s3 0.096 -> 1.24, s1 0.59 -> 6.6 (good stack plans come from
  slowly improving solves above 0.05). Clean reruns: EXP2 (expand, FPOS_ROT=0) screwdriver s2,3,4,6 + cube s40-43; STL2
  (stall 300 / 200 / 0.5) stack s0-3.
- **EXP2 (expand, clean) vs same-defaults ROT, cube s40-43:** 1.3-2.5x faster but s42 loses its robust solve (0.0058 ->
  0.029), s41 0.022 -> 0.037; roundoff-level iterate changes land IPOPT in different local optima (plan quality depends
  on the solver path). Screwdriver s2 0.092 / s6 0.87 vs ILV3 0.005 / 0.0023 (older defaults; same-code control BASE
  running). expand stays OFF by default.
- **STL2 (stall 300 / 200 / 0.5) stack s0-3:** ~2x faster (673-844 s vs 1477-1696 s); s0, s1 equal; s3 0.096 -> 0.139,
  s2 3.6 -> 7.5 (none solved either way). Adopted as default (ABS_STALL=1, 300 / 200 / 0.5).
- **Brush s0 under current defaults (trace trb0b):** thumb 22-31 mm off plan before any contact, touches the brush ~60 mm
  from its planned point; two tips never reach the handle. Controls saturate on 14-22% of steps (a_wz 22%, ffa1 19%,
  mfa1 18%, tha1 14%). Finger servos are weak (kp 1, forcerange +-2): the feed-forward J^T f / kp turns ~0.3 N m into
  ~0.3 rad of target offset, plus tracking-ILC corrections, so targets exceed the commandable range. The IK / Kin ranges
  are not the issue (added Scene.joint_cmd_range = joint range n actuator ctrlrange + offset, ACT_RANGE=1; equal to the
  joint ranges on these tasks -> default off). Missing in the abstract model: per-slot force limits from actuator
  strength (J^T f within each servo's reachable torque given its range) - candidate next fix.

## ~13:15 force caps from actuator strength (user-approved): LP_FCAP (LP) + ABS_FCAP (abstract model), both default off
- force_cap.py: per slot, per kinematic sample, worst-direction force from the slot's own chain joints with available
  torque = min(force limit, gain x distance to the commandable bound) (a position servo cannot push its target past its
  range); median over 200 samples. Brush: LP cap 4 mg/mu = 4.4 N vs finger capacity median 1.6-1.8 N (p10 0.22-0.30);
  pen: LP cap 0.98 N < capacity (not binding); cube (gripper): 5.6 N vs 3.9 N.
- LP: per-slot fmax / f_ref = min(4 mg / mu, capacity) in wrench_lp_sa1 (stage LPs, joint_at_stage) and wrench_lp
  (mode-fixed ranking); prior cache key gains '_fc'. Abstract model: |f| <= capacity per scheduled contact ('force cap').
- Test FC1 (both on) vs FC0 (same code, off): brush + spatula s0-3; FC1 also cube s40-43, pen s0-3 (regression).
- BASE (current defaults, expand off, stall off) screwdriver s2 0.63, s6 1.74 (EXP2 0.092 / 0.87; ILV3 0.005 / 0.0023): expand is not the cause; suspect = rotation-following init (never tested on the screwdriver). Test NOROT (AUTO_ROTINIT=0) s2, s6.
- **NOROT (AUTO_ROTINIT=0) screwdriver s2 0.047, s6 0.0027 robust** vs BASE (rotation init on) 0.63 / 1.74 -> the
  rotation-following init hurt the screwdriver (it also changes the base-rotation composition when the object barely
  turns). Now gated (generic): used only when the task weights orientation and the goal is > 0.2 rad from the start
  (stack 1.2-1.9 rad: on; lifts: off).
- **FC1 (force caps) vs FC0, s0-3: rejected.** Brush s3 0.048 -> 0.64 (s0-2 at rest both); spatula s0 0.19 -> 0.82,
  s2 0.38 -> 0.070, s1 robust both; cube (vs ROT) s40 0.020 -> 0.0077 (solved, not robust), s41 0.022 -> 0.067,
  s42 0.0058 robust -> 0.029, s43 0.030 -> 0.65. The median-capacity cap mainly redirects the grasp choice; the brush
  failure is not force magnitude. LP_FCAP / ABS_FCAP stay off.
