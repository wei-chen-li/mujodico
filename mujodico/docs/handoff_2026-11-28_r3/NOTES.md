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
- 20:05 CS_KSS5 census s0-7 (local; census_ro + an_geo_r3, scratchpad ipx.py for the planned iterates): hand-off true-law class
  NONE 8/8 (cube untouched: push 0, lift 0, metric = start); an_geo straddle EVER 4/8 (light-cube census 1/10), AT END 0/8; all
  explorations hit the 420-iteration cap at sigma 1 with the jaws 20-140 mm off A.  Planned cost p stays within 1-2 % of the start
  for the whole exploration (s1 6.17 -> 6.12; brief excursions at it 275 / 395 with A displaced 12-20 mm are abandoned).  Same
  picture as the round-2 HEAVY x100 census (CH_GripperCubeStack s1: p 6.56 -> 6.53, flat), while the light model pushes
  (CL s1: p 6.81 -> 0.88 by it 90).  => The sticky support removes the push basin exactly as the immovable cube did, and leaves a
  flat landscape: no descent direction toward a grasp+carry from a no-contact start.  Sticky is not a new lever beyond heavy;
  the stack discovery barrier is that, once the push is removed, the far-field attraction alone does not produce a descent
  toward a grasp within the exploration budget (the straddles appear late, it 230-355, and are not kept).  Full KSS5 / CSS5 runs
  still queued (cycles may still convert).
- 20:05 OPS: r3 workers (4 x r3_c, 2 x r3_g) were submitted at 19:55 from another session; 7408036 shows RUNNING since 20:01 but has
  not touched the queue (no lock / started file, empty log): launches still hang.  The cpu2 census lines were moved into
  results/cpu/queue.txt (CS_KSS5 lines dropped, answered locally).

## Round 3b (20:00-, new session)
- 20:00 OPS: Slurm is NOT back.  sbatch accepts and schedules (r3_g workers got an H200 node), but no job started since ~16:00
  executes anything (0-byte logs, nothing popped from the queue, `srun --overlap` into the job hangs); other sessions' new jobs
  (robo_wa 20:00) are stuck the same way.  All r3 jobs cancelled.  scripts/watch_slurm.sh (setsid, log results/probe/watch.log):
  a 1-CPU probe every 10 min; when one PRINTS, it submits 4 cpu_worker + 2 gpu_worker and exits.
- CS_KSS5 local census (sticky mu 5 stack, s0-8, finished/died at s9): census_ro hand-off class NONE 9/9 (no push, no grasp,
  cube dz 0.6 mm); an_geo straddle EVER 4/9 (light M03 1/10), at end 0.  The sticky model removes the push basin, and nothing
  replaces it.
- WHY the straddles vanish (s5 profile + scripts/analysis/defect.py, pbdef.py): the iterate is dynamically consistent
  at the stage switch (|iter - rollout| 0.2 mm at it 320, jaws 5-7 mm off the faces), but stage 2 restarts from the PLAN-BEST
  read-out iterate, and the pool contains the restoration-mode iterate that triggered --ip-reproject: at s5 it 40 the IP STATE
  carries cube A 176 mm to the goal (p 0.615 vs 5.35) while the rollout of its controls moves A 0.1 mm.  Stage 2 starts from
  that garbage (stage2 source == a reproj iteration in 6/8 seeds: s2 20, s3 40, s4 55, s5 40, s7 15, s1 30).
  Scope: in ALL stored runs this happened 1/166 full runs (CPJMRH) and 0/60 other censuses -> specific to the sticky model
  (stiff table friction -> restoration steps), not behind the earlier stack / lift numbers.
- FIX (opt-in, shared code): lfddp_v_dump_rs.py PB_CLEAN=1 keeps Sip.mode == 1 iterates out of the plan-best pool (backup
  results/lfddp_v_dump_rs_pre_pbclean.py.bak).  Default behaviour unchanged.  All sticky lines in results/cpu/queue.txt now
  carry PB_CLEAN=1; new census CS_KSS5P (sticky 5 + PB_CLEAN, s0-9) runs on the local node, one slot
  (results/local/queue.txt, rows/logs -> results/cpu).
- 20:15 partition probes (trivial job, 1 CPU): ice-bw-gpu EXECUTES (RTX PRO 6000 Blackwell, node atl1-1-03-020-34-0; jax 0.11.2
  sees it, jit OK); ice-gpu, pace-cpu, pace-gpu (needs `-q pace-grade`; default QOS rejected) RUN but print nothing (hung);
  ice-cpu / coe-gpu / ice-bw-cpu pending.  3 of 4 bw nodes are stuck in 'comp'; the working one had 2 free CPUs.
  scripts/gpu_worker_bw.sbatch (ice-bw-gpu, 1 GPU, -c 2, 48G, 8 h) = job 7408155, pulling results/gpu/queue.txt (2 slots):
  ABSRE s0-4 + ABSRS s0-4 started 20:18.
- 20:25 (original r3 session) the 20:05 "sticky = heavy, flat landscape, not a new lever" reading is QUALIFIED by the round-3b
  stage-2 restart diagnosis above (plan-best pool picks the restoration-mode iterate); judge the sticky model on CS_KSS5P
  (PB_CLEAN=1), not on CS_KSS5.  The original session stops launching work here; round 3b owns queues / workers / watcher.
- 20:32 cube CPU queue also on ice-bw-gpu (user request): scripts/cpu_worker_bw.sbatch (the partition REQUIRES --gres=gpu:1;
  -c 6, 40G, 2 slots; the lines keep JAX_PLATFORMS=cpu) x2 = jobs 7408229, 7408230.  Pending: the one live bw node is 96/96
  allocated and ~14 jobs from other sessions are queued ahead.  Queue order: CS_CSS5 s1-3, CS_KSS2 s0-1 censuses, then full
  KSS5 / CSS5 / KSS2 (all PB_CLEAN=1).  CS_KSS5P census stays on the local node.
- 20:42 CS_KSS5P s5 (PB_CLEAN): stage 2 now starts from it 320 (the near-straddle) as intended, BUT the stage-2 IP dies on its
  first iteration with status 6 = STEP_ERROR (search direction fails even at max regularisation -> likely non-finite KKT
  pieces at that start); the reproj fallback then has no source (_good/_last0 reset at the switch) and restarts from ZERO
  controls -> NONE again.  Same in ALL stored runs: step_error right after stage 2 = 5/927, namely KHCK 4/4 (the fixes-round
  "stage 2 from the iterate" arm, reported 0/9) + this one.  So "iterate start barely helps" was never actually tested: every
  KHCK stage 2 died at once and restarted from zero controls.
- FIX attempt (opt-in, shared code, same backup): lfddp_v_dump_rs.py STAGE2_FIX=1: if the stage-2 start returns status 6, print
  a diag line (finite x / w, |u|, |c| ranges) and retry starts in order zeroC (rollout states, contact vars 0) -> src (raw
  stage-1 iterate) -> zeroU (zero-control rollout = old behaviour), keeping the first that is not status 6 (rst_log 's2fix').
  (A first variant that made reproj fall back to the stage start was reverted: reproj = same rollout -> same failure.)
  Local census now CS_KSS5F (PB_CLEAN + STAGE2_FIX, s5 first); every cube line in results/cpu/queue.txt carries both flags.
- 21:05 CS_KSS5F s5: STAGE2_FIX diag at the switch: x / w FINITE, |u| <= 1.37, contact vars all > 0 (min 7.5e-5, max 0.106);
  the status-6 failure comes from starting the IP at the rollout's (tiny, positive) contact variables; 'zeroC' (same rollout
  states, contact vars 0) runs normally (status 0) -> stage 2 continues from the near-straddle.
- 21:08 CS_KSS5F s5 result: NONE (metric 5.348).  Stage 2 ran 25 its from the it-320 pose, but that pose is NOT a straddle:
  pads on ADJACENT faces F+x / F-y (opp 0.00), jaw axis psi -13..-21 deg off the cube, wrist yaw change 3.8 deg max -> the
  jaws pinch a vertical edge (no lift possible).  At it 345 a reproj restart hit the same STEP_ERROR (rollout contact vars)
  and fell back to nothing -> extended STAGE2_FIX to reproj starts (retry with contact vars 0, rst_log 'rpfix').
  Local census continues s2, 3, 7, 1, 0, 6, 8, 9, 4 with the extended fix.
  Reading so far: the two solver bugs explain why stage 2 never continued from late iterates; the remaining stack blocker
  in the sticky model is the approach geometry (edge pinch at |psi0| ~ 20 deg; wrist yaw not used), the same sector effect
  as the cube jaw collapse (collapse-restoration notes, 2026-11-27).
- 21:35 CS_KSS5F s2: NONE, no straddle ever (stage 2 from it 85, no step error).  Sticky census with all fixes: 0/2 so far
  (plus 9/9 NONE before them) -> the sticky model removes the push but creates no path to a grasp (lift = 5% of the stack metric).
  Queued instead the heavy early-stage arm whose straddles WERE real (fixes round: stack straddle 4/4) but whose iterate-start
  stage 2 always died (KHCK, step error 4/4 -> zero controls): CS_KHCKF census s0-9 (local queue, front) and KHCKF full s0-9
  (results/cpu/queue.txt, front) = KHCK line + PB_CLEAN=1 STAGE2_FIX=1.  Remaining sticky census seeds stay behind them.
- 21:59 CS_KHCKF s0 (heavy x100 + FCAP 0.5 + iterate start + fixes): NONE.  (1) the stage-2 SOURCE is plan-best = it 40,
  while the straddle appears at it 85 -- against an immovable cube a straddle never lowers p, so plan-best cannot select it;
  (2) the raw heavy-model iterate (contact vars up to 8.4 = pressing the immovable cube) fails as a true-model start even with
  zeroed contact vars (zeroC 6, src 6); only zeroU (old behaviour) runs.  -> new opt-in STAGE2_SRC=last (lfddp_v_dump_rs.py:
  stage 2 from the LAST stage-1 iterate instead of plan-best).  KHCKF lines replaced by KHCLF = KHC (FCAP 0.5, STAGE2_SIM
  rollout start) + STAGE2_SRC=last + PB_CLEAN + STAGE2_FIX: census CS_KHCLF s0-9 local (front), full KHCLF s0-9 bw queue.
- 22:00 Allegro on ice-bw-gpu (after ~75 min of cold XLA compiles on 2 CPUs; ~5 min / seed afterwards): ABSRE s0 SOLVED at T
  (0.0091; ABSR s0 0.607) but persist_generic: held 1.97, persist 85 -> TRANSIENT like every ABSR solve.  ABSRS s0, s1 miss
  (0.569, 0.613; ABSR 0.607, 0.613).
- 22:30 OPS: all 4 ice-bw-gpu nodes now in COMPLETING (the live one MIXED+COMPLETING, 22 idle CPUs): Slurm places no new job
  there -> r3_cbw x2 stay pending.  The running r3_gbw (7408155) is healthy.  ice-cpu probes still never execute.
- 22:30 CS_KHCLF (heavy x100 + FCAP 0.5 + rollout start from the LAST stage-1 iterate + fixes) s0-2: s1 CARRY (held 80 steps,
  8 airborne, A moved 142 mm toward B, metric 2.655 from ~6; first grasp-carry hand-off on any full-stack census -- previous
  censuses PUSH / NONE only); s0, s2 NONE (straddle at it 85 / 45 but gone by it 320, then a reproj at 325 with NO source ->
  zero controls).  Re-applied (under STAGE2_FIX) the reproj fallback = stage-2 start (now safe: reproj also retries zeroC).
- Allegro (bw GPU) s0-4: ABSRE 1/5 at T, ABSRS 2/5 at T (s3, s4), ABSRSE s0 miss -- ALL transient (held 1.97-3.37).
  Baseline ABSR s0-4 1/5 (transient).  Neither the slack deadband nor the thumb floor produces a held pinch so far.
- 23:15 queued (user OK) two census arms, local queue, seed-interleaved, after KHCLF s9 and before the leftover sticky seeds:
  CS_KHRLF  = mass ramp x100 -> x10 (RAMP_N 100) -> true (the fixes-round KHR line) + STAGE2_SRC=last + PB_CLEAN + STAGE2_FIX
              (does a gradual mass ramp keep the heavy-stage straddles through the switch?  KHCLF: straddle ever 7/7, at end 1/7)
  CS_KHCLFY = KHCLF + exploration-only wrist-yaw effort floor: --effort-amin 0.3 --effort-amax 0.1 --effort-act 5,6,7
              (yaw acq 0.024 -> rho 0.08; jaws as before; other actuators untouched).  Wrist-yaw change was <= 4-10 deg in every
              census so far; misaligned seeds end in edge pinches.
- KHCLF census s0-6: CARRY 2 (s1, s5), PUSH 1 (s4), NONE 4; straddle ever 7/7, at end 1/7.
- 23:25 OPS: scratch FILE quota full (997,820 / 1,000,000) -> new files failed; removed mujodico-dev/cache/mujodico_ippas
  (~11k files, stale since 11-24; pace_env uses node-local /tmp) with the user's OK; the user freed files elsewhere -> 947,753.
- 23:33 the user's idle interactive allocation 7402182 (ice-bw-cpu, atl1-1-03-020-34-0, 16 cores / 32 GB, ends 03:40) now runs
  two pull workers via `srun --jobid=7402182 --overlap`: 3 slots on results/local/queue.txt (censuses; the interactive-node
  worker keeps 1 more slot) and 2 slots on results/cpu/queue.txt (full KHCLF first).  Logs results/local/worker_7402182_*.out.
  Sticky census leftovers parked in results/local/parked_sticky.txt (11 GB each, dead arm).  Lines cut at 03:40 must be re-queued.
- 00:10 7402182 OOM: heavy-cube censuses use ~7 GB (not 2.5), full runs similar; 5 solvers > 32 GB -> 31 oom_kills: all 5 full
  KHCLF lines and 10 census lines died.  Both steps cancelled; killed lines re-queued (partial census logs deleted); sticky
  CPU-queue lines parked in results/cpu/parked_sticky.txt.  Relaunched: 2 census slots + 1 full slot (~21-24 GB).
- 00:15 census so far (COMPLETED runs only; killed runs left partial CS_*.pkl dumps that census_ro / an_geo still read --
  ignore rows with small 'it' until the re-queued runs overwrite them):
  KHCLF s0-9: CARRY 2 (s1, s5), FLICK 1, PUSH 3 (s4, s7, s9), NONE 4.
  KHRLF (mass ramp + last-iterate hand-off) s0, 1, 4, 6: PUSH 3 (s0 275 mm, s4 102 mm, s6 155 mm), NONE 1 -- the x10 middle
  stage turns the straddle into a push (preliminary, n = 4).  KHCLFY: only s3 complete (not a carry).
- 00:25 completed census: KHRLF s0, 1, 4, 6 = PUSH 3 / NONE 1; KHCLFY s0, 1, 2, 3, 7 = PUSH 3 (s1 was CARRY in KHCLF), NONE 1,
  FLICK 1 -> neither the mass ramp nor the yaw floor helps so far; both open more ways to slide the cube than to lift it.
  Allegro ABRRS s0-4 0/5, ABRRSE s0-2 0/3 (the robot-rest hold term loses the transient solves, finds no held one).
- 01:45 Allegro ABRRS (ramp + robot-rest hold + HELD_SEL=5 + slack deadband) s0-8: s5, s8 SOLVED AND HELD (persist_generic: held
  0.0000, persist <= 0.0005) -- the first held Allegro solves this round (ABRR baseline s0-9: 1/10 held).  ABRRSE (+ thumb floor)
  s0-6: s6 borderline (row true_goal 0.012 = miss; persist_generic held 0.0009 / persist 0.0046 -- the two use different hold
  windows).  ABSR* arms (no hold term): every solve transient.  n is small; ABRRS s9 / ABRRSE s7-9 still to come.
- 01:45 full KHCLF (all fixes) s0 miss 1.047, s1 miss 0.283 (s1 = the census CARRY seed; best stack full-run metric this round);
  s2-9 queued on 7402182 (1 slot; allocation ends 03:40, remaining lines must be re-queued elsewhere).

## Where things stand (01:45, 2026-11-29)
Solver changes this round, all opt-in env flags in handoff_2026-11-25_mech/scripts/lfddp_v_dump_rs.py (defaults unchanged):
  PB_CLEAN=1     restoration-mode iterates stay out of the plan-best pool (stage-2 source)
  STAGE2_FIX=1   on STEP_ERROR at the stage-2 start retry with contact vars 0 (then raw iterate, then zero-control rollout);
                 same retry for reproj starts; a reproj right after a stage switch restarts from the stage start, not zero controls
  STAGE2_SRC=last  stage 2 (and each ramp stage) starts from the LAST iterate of the previous stage instead of plan-best
Stack census (first exploration + switch), full-stack GripperCubeStack:
  light (old)          straddle 1/10, hand-off PUSH / NONE
  sticky table mu 5    NONE 11/11 (edge pinches, no lift signal)        -> dead, lines parked
  KHCLF heavy x100 + FCAP 0.5 + last-iterate rollout start + fixes:  CARRY 2/10 (s1, s5), PUSH 3, NONE 4, FLICK 1
  KHRLF mass ramp variant: mostly PUSH (x10 stage makes sliding feasible);  KHCLFY yaw floor: no carries (more pushes)
Allegro: only the arms WITH the hold objective (ABRR*) produce held solves (ABRRS 2/9); exploration fixes (slack, thumb floor)
  alone change nothing about conversion.
Next (proposed): (1) full KHCLF s2-9 and its unseen seeds; (2) why 8/10 KHCLF straddles do not survive the switch
  (an_geo --prof on the census pkls: when is the straddle lost, under which model); (3) ABRRS on more seeds (s10-19) to see
  whether 2/9 held is real; (4) adopt PB_CLEAN / STAGE2_FIX as defaults only after the lift gate (FPJMR) passes with them.
- 01:50 FINAL census (s0-9 each): KHCLF CARRY 2 / PUSH 3 / NONE 4 / FLICK 1; KHRLF (mass ramp) NONE 5 / PUSH 5, no carry
  (straddle at end 2/10; it DOES rotate the wrist, yaw change median 21 deg); KHCLFY (yaw floor) CARRY 1 (s5: held 77 steps,
  58 airborne, metric 3.98) / PUSH 6 / NONE 2 / FLICK 1.  Neither change beats KHCLF; both mostly add pushes.
