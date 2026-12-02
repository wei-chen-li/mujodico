# Allegro bar recipe -> original Allegro tool tasks (2026-11-29 evening)

Question (user): do the AllegroBarLift insights (ABRFS: 17/32 held on fresh seeds vs ABRRS 9/32, p 0.013) transfer to the
original six Allegro bench tasks (handoff_2026-11-23_bench: Hammer, Screwdriver, SpatulaFlip, PenBoard, BrushSweep,
EraserWipe)?

Prior state: those tasks were last run 11-24 (V15L) and 11-27 (T_BASE/T_ALL/T_ADAPT, hammer + screwdriver s0): 0 valid
solves; hammer / screwdriver end at the do-nothing metric. Never run with the held goal, mass ramp, slack or FEFF.

## Setup
- `scripts/tool_tasks.py` (imported by plfv_dump.py; backup `results/plfv_dump_pre_tools.py.bak`):
  `<Tool>H` (held goal), `<Tool>HHeavy100/10` (tool body mass+inertia x100/x10, planning ramp),
  `<Tool>Lift` / `LiftH` / `LiftHHeavy100/10`: diagnostic, same scene and start, goal = the tool lifted 8 cm at rest, any
  orientation, 75 steps = exactly the AllegroBarLift cost.  Separates "does grasp discovery transfer to the tool shapes"
  from "can the solver also USE the tool".
  tasks_tools_b builds its scene with `allegro_tool_scene`, which the fix_tasks clock hook missed -> hooked here.
- `scripts/check_tool_tasks.py`: all 24 variants build; clock present; heavy x100 on the tool (all tools are one body);
  zero-control metric = start metric (lift 0.64; full tasks as the bench table).
- `scripts/tool_abr.sh <Task> <a:b> <label> [VAR=val]`: the ABRRS line of allegro_abrrs.sh with the task's own ramp;
  `FEFF=1` = ABRFS.
- Arms (queue `results/gpu/queue.txt`, 2 H200 workers x 6 slots, jobs 7417609/10):
  LFS = lift, ABRFS, s0-4 | LRS = lift, ABRRS baseline, s0-4 | TFS = full task, ABRFS, s0-2 | TRS = full task, ABRRS, s0-2.

## Log
- 19:55 queue + workers submitted (pending: Resources).
- 21:23 both H200 workers started (6 slots / 16 cores each).  21:50 CPU-bound: load ~30 on 16 cores, ~1.5 cores per process,
  GPU 0-83 %, ~26 min per lift seed.  H200/H100 nodes have <= 8 free cores, A100/A40/L40S nodes have free cores but no free GPU.
  -> 2 more workers on ice-bw-gpu (RTX PRO 6000 96 GB, -c 24, 6 slots, TOOL_MEMFRAC 0.14): 7418225/6.  Unstarted full-task
  lines split per seed (36 lines).
- 21:49 first row: LFS ScrewdriverLiftH s0 miss 0.6384 (= do-nothing).
- 21:53 CPU multi job 7418234 (ice-cpu coe-grade, 10 tasks x 8 cores, JAX_PLATFORMS=cpu; no GPU-minute cap) started; bw workers
  pending on MaxGRESRunMinsPerUser (GPU-minute cap shared with the account's other GPU jobs).
- 22:00 LFS ScrewdriverLiftH s0, s1: both returned plans = do-nothing (wrist travel 0, metric 0.6384), every true iterate ~0.638:
  bar miss type (a) "no approach".  scripts/tool_stats.py (gaps / pinch / lift per stored plan).  Start geometry (thumb / finger
  gap): bar 105-134 / 70-76 mm; hammer 101 / 59-70; screwdriver 93-114 / 57-72 (same wrist start as the bar: distance is not
  the difference); spatula 60-83 / 60-92; pen, brush 52 all tips (hand right above the tool); eraser thumb 32, fingers 53.
- 22:00 INCIDENT: scratch FILE quota 99.7 % (996,929 / 1M).  ~17k files in the last hour = XLA GPU per-fusion autotune cache
  in the shared IPPAS_JAX_CACHE (pace_env.sh, 15:15 change) written by these GPU workers compiling 6 new tasks; the rest of the
  1M is other projects (rescue_runs 138k, mpm_trajopt 96k, envs 87k, cache_rss 82k, gpu_stl 81k, ...).  Effects: LFS EraserLift
  and LRS PenLift lines died after s0 (Errno 122 writing the temp model XML); the queue pop could not write its tmp file, so
  the first CTRL line was handed to ~5 slots (duplicates killed by PID; .started has ~230 junk entries from 22:00).
  Fix: autotune dir removed (also removed concurrently by someone else) -> 97.3 %; tool_abr.sh now uses a node-local cache
  (IPPAS_JAX_CACHE=/tmp/$USER/mujodico_ippas_tools).  Lost seeds re-queued (EraserLift LFS 1:5, PenLift LRS 1:5).
- 22:00 Bar control (CTRL = tool_abr.sh on AllegroBarLiftH, PACE ABFS0-solved seeds 53, 55, 61) queued first: checks the
  wrapper reproduces ABRFS.
- 22:20 first lift results (tool_stats.py, persist_tools.py = persist_generic with the tool variants):
  * LFS ScrewdriverLift s4 SOLVED, held 0.0004, persist 0.0006: thumb+finger pinch 55 steps, tool up 80 mm, xy 0.3 mm.
    LFS s0-3: do-nothing (wrist travel 0).  LRS s0 SOLVED (0.0026) -> both arms can lift the screwdriver; seeds disagree.
  * LFS BrushLift s0 near: replay metric 0.0109 (row 0.0193), held 0.0116: real pinch 39 steps, 71 mm (9 mm short).  LRS s0 0.578
    (finger contact, 8 mm tip-up).
  * LFS EraserLift s0 0.366: pinch 59 steps, 22 mm lift.  LRS PenLift s0 0.319: lifted 54 mm briefly (3 pinch steps).
  * LFS PenLift s0, s1 do-nothing (wrist 0-3 mm).  Hypothesis to check: FEFF charges (F/kp)^2 and tools_b fingers have kp 1
    (bar / tools_a: 3) -> a 1 N squeeze costs 9x the bar's.  Brush (also kp 1) contradicts it on n=1.
  * Spatula: LFS s0 0.629, LRS s0 0.616, s1 0.617: fingers reach the spatula, thumb 4-31 mm, no pinch.
- 22:27 quota again 98.3 %: autotune cache refilling (3.5k files / 25 min) from GPU lines started before the fix.  The shared
  autotune dir is now a placeholder FILE (writes fail with a warning only; rm the file to re-enable).  Quota 84.8 % after this
  and other sessions' cleanup.
- 22:45 CTRL bar s55 0.0028, s61 0.0022 (PACE ABFS0: 0.0029, 0.0027): the wrapper reproduces ABRFS.
- 22:45 checks: SpatulaLift LFS s2 SOLVED and persistent (pinch 54 steps, 80 mm, persist 0.0001); s3 near 0.022 (pinch 24,
  67 mm).  BrushLift LFS s3 0.0049 held 0.0002 but persist 1.93 (drops once the last command is held: transient-type).
  HammerLift LFS s0-3: fingers pressed INTO the handle (mj_geomDistance -8..-23 mm: check), thumb 15-35 mm away (s3 0.4 mm,
  8 pinch steps), hammer tipped up 7-10 mm -> metric 0.51-0.54.  Approach without thumb closure (bar miss type b/c).
  Full task: TFS HammerH s0, s2 = 0.1566 (do-nothing).
- 23:10 TFS ScrewdriverH s1 0.0535 (from 2.47) is INVALID: the screwdriver is ejected at step ~40 (no contact afterwards; flies
  to xy -54 m, z up to 6 m) and the screw spins ~105 deg in the same burst, then relaxes to 1.69-1.71 rad.  Simulation blow-up /
  ejection exploit accepted by the true-law judge (same class as the 11-24 eraser toss).  CPU replay metric 0.0188 vs row 0.0535
  (chaotic).  -> every full-task result is screened for tool ejection before counting (scripts/sanity_tools.py).
- 23:20 sanity_tools.py over all plans: every lift / CTRL / hammer-full plan ok; TFS ScrewdriverH s1 AND s2 are EXPLOITS (tool
  thrown 54 / 65 m, 29 / 31 m/s): the full screwdriver task's best basin under the recipe is an ejection that spins the screw.
  Device sensitivity: CPU replays of GPU-planned plans differ, e.g. LFS BrushLift s1 0.0005 (row 0.0286), LRS BrushLift s1 0.0077
  (row 0.0509); rows (solver-device judge) are the official numbers.
- 23:20 LFS PenLift s3 0.0266 (CPU job): the recipe does approach the pen on some seeds (s0-2 no-approach).
- 23:45 TFS BrushSweepH s1 0.0116 (from 1.50) is an EXPLOIT too: hand-brush contact only once (thumb, k70), then at k~105 the
  brush launches at 100 m/s (69 m away) and flicks both crumbs into the pan.  3/3 full-task "progress" results so far are
  true-law blow-up ejections -> the full-task judge needs a physical-validity guard (tool speed / workspace) before any
  full-task number means anything; not a solver-recipe question.  Lift tasks: no ejections in any plan.
- 23:45 Pen: LFS s3 0.0266, s4 0.0274 near; LRS s1 0.0262 near, s2 do-nothing.
- 23:55 TFS PenBoardH s1 0.0112 (replay 0.0107) is GENUINE tool use (first on this task; it never left 0.216 before): pen in the
  hand 133/151 steps, max 41 mm up, no ejection; pins end at -10.7 -12.0 -7.3 -8.9 -10.5 mm (goal -12 each); only pen-pin
  contacts.  s2 0.147: pen held 65 steps, pin0 pressed fully.  Sanity: TFS BrushSweepH s0 (0.88), SpatulaFlipH s1 (0.67), hammer
  s0-2 (do-nothing) clean; screwdriver s1/s2 and brush s1 = ejections.
- Lift final: LRS PenLift s1 0.0262 near, s2/s3 do-nothing; LRS EraserLift s1-4 0.21-0.29.
- 00:10 TFS SpatulaFlipH s2 row 0.014 (CPU replay 0.0019), sanity ok: k36-57 the spatula slides under the toast, k57-63 wrist +
  spatula sweep up/forward together (spatula to 86 mm), the toast is scooped, rotates 180 deg airborne and lands at the goal
  (y 158 vs 162 mm), at rest; the spatula is then flung ~0.3 m and lands on the table.  A dynamic scoop-flip: plausible tool use
  (my hand-on-tool counter, 2/151, misses the hand links that carry the spatula -- body-name filter; check).
  TFS EraserWipeH s2 0.045 (replay 0.038), sanity ok, but hand-on-eraser 1/121 while eraser-ink contacts 133: probably the
  11-24 tumble pattern (eraser knocked over the pins) -- to check.  TFS EraserWipeH s0, s1, SpatulaFlipH s0, PenBoardH s0: do-nothing.
- 00:20 TFS BrushSweepH s2 "SOLVED" 0.0051 is an EXPLOIT: robot never touches the brush (0/131 recorded states); at k~95 the
  brush launches at 160 m/s (140 m away) and knocks both crumbs into the pan.  Ejection count: screwdriver s1, s2, brush s1, s2.
  The brush / screwdriver true-law models admit a robot-triggered blow-up; with zero controls they stay at rest.
- 00:25 queue empty, 15 lines running; cancelled the pending bw workers 7418225/6 (nothing left to run).
- 00:30 robot-tool contact over ALL robot bodies (mj_forward contacts at each recorded state): PenBoardH s1 133/151 steps (>=2
  bodies 107) = grasp; EraserWipeH s2 1/121, eraser ends rolled -180 deg = knocked over / tumble (not tool use); SpatulaFlipH s2
  2/151 although the spatula sweeps with the wrist during the flip -> mechanism UNCLEAR (true-law contacts not visible to
  mj_forward's contact list, or a non-physical drive); needs a render before counting.  Only PenBoardH s1 is confirmed tool use.
- 01:00 CORRECTION: the hand-tool contact counts above used mj_forward's contact list, which misses the true law's fingertip-tool
  contacts.  Geometric distance (mj_geomDistance) shows fingertips 5-15 mm INSIDE the tool while it moves (deep soft contact).
  * TRS BrushSweepH s2 "SOLVED" 0.0016 (replay 0.0004), sanity ok: fingertips push the brush (no grasp) and the brush (only)
    sweeps both crumbs into the pan = non-prehensile tool use, plausible except the penetration depth.
  * TFS SpatulaFlipH s2: fingertips work the spatula to k~40, then flick it (hand 12-154 mm away at k60-65, spatula ~1 m/s); it
    slides under / flips the toast onto the goal.  Within the guard limits, but a thrown spatula.
  * TRS ScrewdriverH s2 0.765: mild ejection (4.6 m/s, 3.7 m).  TRS s1 1.30 ok.  Pen s1 (TFS) stays the only grasp-and-use.
- 00:50 VGUARD (opt-in, lfddp_v_dump_rs.py; backup results/lfddp_v_dump_rs_pre_vguard.py.bak): free bodies must stay in
  |x|,|y| <= 0.5 m, z <= 0.5 m, speed <= 3 m/s over the whole true rollout, else key + 10 in true_eval / true_one (line search,
  cycles, LPEC acceptance) and true_metric; rows report vguard / valid / vg_viol (computed always).  tool_abr.sh sets VGUARD=1.
- 01:10 VGUARD smoke test (GripperCubeLiftGrasped s0, CPU): solved 0.002, row vguard true / valid true / vg_viol -0.39.  Queued the
  guarded full-task reruns TFG (recipe) / TRG (baseline), 6 tasks x s0-2, CPU job cpu_multi12.sbatch.
- 01:10 GIFs (results/gifs, scripts/render_gifs.py + gif_spec*.json): 8 lift solves + bar control, full tasks pen s1 (TFS),
  spatula s2 (TFS), brush s2 (TRS), exploits brush s1/s2 + screwdriver s1 (TFS), eraser s2 tumble.  Seen in frames: pen s1 =
  the pen lies FLAT under the fingertips and is rolled over the pins (barrel presses them; not tip writing); spatula s2 = pushed
  under the toast then flicked, toast lands flipped on the goal.
- 01:25 GIF gallery (private artifact): https://claude.ai/artifact/SFT7XXuW2qW3hxAvoqRoMu
- 01:45 (user) smoothing arm + held-tool condition.  tool_tasks.py: <Tool>T / TH / THHeavy100/10 = original goal + tool z =
  start + 5 cm (weight 100, = lift tasks) + tool at rest at the end (a tool can rest in the air only if held; no contact term).
  Start metric +0.25.  Arms (all FEFF=1 recipe, VGUARD=1, s0-2, 6 tasks): TSG = original + smooth_patch (SMOOTH_KAPPA 0.01 robot
  joint velocity, SMOOTH_OV 10 hinge on free-body speed above SMOOTH_VMAX 0.5 m/s; 0.5 not 0.3 so a toast flip is not charged);
  THG = held-tool task; THS = held-tool + smoothing.  Queue interleaved TFG/TSG/THG/THS per task-seed, TRG (guarded baseline) last.
- 02:30 first guarded / smoothing / held-tool rows (screwdriver): TFG s0, s2 = do-nothing (s2 was an ejection unguarded -> the guard
  rejects it, no valid alternative); TSG s0, s2 do-nothing; THS s1 do-nothing; THG s0 2.65 (start 2.716).
  THG ScrewdriverTH s1 0.108 (replay 0.091), valid: the screwdriver is GRASPED the whole time (7-16 finger segments on it from k10,
  lifted 20-44 mm, max 0.5 m/s) and ends held at 50 mm (goal 70); at k125-140 the held blade swipes SIDEWAYS across the screw head
  (screwdriver ~horizontal at the block top) and levers the screw 0 -> 1.36 rad (goal 1.571).  Held-tool fixes the grasp / no-flick
  part; the use is still unintended (lateral lever, not axial driving).  GIF results/gifs/full_screwdriver_s1_THG.gif.
