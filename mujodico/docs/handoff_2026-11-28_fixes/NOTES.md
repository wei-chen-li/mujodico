# Fixes session 2026-11-28 (user away ~8 h): fixes 1-4 + fallbacks on cube stack and Allegro bar lift

Starting point: handoff_2026-11-27_diag/NOTES.md (sections 1-6).  Fix 5 (deflation) not approved, not run.

## Setup
- Compute: 5 CPU slices (ice-cpu, 18 cores, 4 solver slots each; jobs fx_c), 1 H200 (3 h, fx_g); pull queues
  results/cpu/queue.txt and results/gpu/queue.txt (handoff_2026-11-25_mech/scripts/dispatch_pull.sh).
- Code (all opt-in, defaults unchanged):
  - scripts/fix_tasks.py (imported by plfv_dump.py; backup ../handoff_2026-11-25_mech/results/plfv_dump_pre_fixes.py.bak):
    `<Base>Heavy100` planning models (fix 2), `GripperCubeStackGrasped{Sym,StaticB,Mu07,Ryaw,SymRyaw,SymRyawMu07}` (fix 4),
    `GripperCubeStackSym*`, `AllegroBarLiftHeavy1000`.
  - lfddp_v_dump_rs.py `HELD_SEL=K` (fix 1): incumbent selection / stop / reported true_goal on the held metric (max
    over the last K+1 states); rows also carry `metric_T` (plain metric at T).  Backup results/lfddp_v_dump_rs_pre_heldsel.py.bak.
  - scripts/census_ro.py: true-law class of the first-exploration hand-off.

## Arms
| fix | label | what |
|---|---|---|
| 1 | FHS | held lift (GripperCubeLiftH) + HELD_SEL=5, FPJMR recipe, s0-19 (vs FPJMRH 10/20 at T, 1/20 held) |
| 2 | CL_/CH_<task> | first-exploration census, light (M03, current) vs heavy (x100 A and B) early stage, stack / carry / lift s0-9 |
| 2 | KHV / FHV | full solves with the heavy early stage: stack / lift s0-9 (KPJMR stack 0/20, FPJMR lift 16/20 s0-19) |
| 3 | ABSD | Allegro staged heavy bar (x100, first 160 its, FFM 0.05) with dumps, s0-3 (conversion diagnosis) |
| 3 fb | ABSR / ABSL | + mass ramp (x10 middle stage) / + LQR read-outs everywhere, s0-9 |
| 4 | G2B / G2Sym / G2SB / G2Mu / G2SR / G2All | grasped stack: baseline / yaw mod 90 / static B / planning friction x0.7 / sym + wrist-rotation R x0.08 / all |

## Log
- 00:55 ABSD (Allegro, x100 bar for 160 its, STAGE2_SIM): 0/4; hand-off = iterate (true law never improved on r0).
  scripts/allegro_stages.py: during stage 1 the TRUE rollout of the read-outs is opposed (thumb and finger 0-5 mm) but
  the true bar is shoved 40-85 mm sideways and r RISES (0.64 -> 0.9-1.8): the heavy-bar plan presses hard (pressing
  is free; a x100 bar needs large forces), the light true bar flies.  After the switch (rollout under the true-mass
  model) the thumb is 7-48 mm off and never comes back.  Immobility fixes the approach geometry but makes the forces wrong.
- 01:30 MONITOR (user request): Slurm job fx_mon (scripts/monitor_session.sbatch, --begin 04:35, until 09:30) launches a
  separate headless Claude session that checks this session (transcript age; stopped if >= 90 min) and the fx_ jobs,
  replaces dead allocations / dispatchers, and writes results/monitor/report_*.txt; if this session is stale it resumes
  it with `claude -p --resume eac93abf-... --permission-mode auto` (at most 3 times).  Headless claude verified on a compute node.
- 01:25 fix 2 on the cube: FHV (heavy x100 early stage, lift) 0/5 where FPJMR solves 4 of the same 5 seeds (classes
  FLICK 3, PUSH 1, NONE 1; no step with both jaws on the cube); KHV (stack) 0/2, PUSH.  Same mechanism as Allegro: an
  immovable planning object makes pressing free and the true object is shoved.  Remaining FHV lines dropped.
- ABSK (Allegro, stage 2 starts from the stage-1 ITERATE, not the true-mass rollout, = cheapest 'keep the contacts'): 1/8 so far.
- New refinement queued (GPU): FCAP force cap (scripts/fcap_patch.py): robot-object normal forces <= FCAP N in the
  early-stage planning model only (unit check: 4 capped contacts on the gripper stack, 6 on the Allegro bar, run model
  untouched).  Arms ABSC05 / ABSC2 = ABS + FCAP 0.5 / 2 N.
- 01:40 fix-2 CENSUS on the cube (an_geo straddles: true normals, opp >= 0.3, both gaps < 6 mm; census_ro = class of the
  true rollout of the hand-off): straddle EVER light (M03, current) vs heavy x100: stack 1/10 vs 4/4, carry 1/10 vs 4/4,
  lift 9/10 vs 7/7; AT END of the exploration heavy only 1/4, 1/4, 1/7; hand-off rollouts PUSH / NONE.  An immovable early
  object makes the jaws straddle on EVERY task (incl. stack and carry, where the light model almost never does), but the
  straddle is lost after the switch to the true-mass model (same as Allegro).  Discovery is no longer the limit; the switch is.
  Queued: KHC / KHCK (stack: heavy + FCAP 0.5 N, rollout vs iterate start), FHC (lift no-regression), CHC census.
- 02:10 FHS (fix 1, held lift + HELD_SEL=5): 3/7 HELD (true_goal = held metric) vs FPJMRH 1/20 held; ABSC05 (Allegro,
  heavy + FCAP 0.5 N) 2/10 vs ABS 1/10, ABSK 1/10; G2B (grasped stack baseline rerun) 0/7 (earlier G2StackG 2/10).
  Queued Allegro ABSCK05 (cap + iterate start), ABSC02 (cap 0.2 N).
- 04:35 session was STOPPED ~02:53-04:35 and resumed by the monitor job (jobs healthy, nothing lost).
- 04:40 results so far:
  - fix 1: FHS 6/18 HELD (vs FPJMRH 1/20 held; FPJMR reaches the goal at T in 16/20 but never holds).
  - fix 2 + cap: stack KHV 0/10, KHC 0/8, KHCK 0/9; lift FHV 0/10, FHC 0/6 (regression vs FPJMR) -> the heavy early stage
    is NOT a usable cube fix, with or without the force cap.  Allegro: ABSC05 2/10, ABSC2 1/10, ABSC02 0/10.
  - fix 3: Allegro ABSK 1/10, ABSCK05 0/9, ABSR (mass ramp) 1/5 so far.
  - fix 4 (grasped stack): G2B 2/10, G2Sym 1/7, G2SB (static B) 0/5, G2Mu (friction x0.7) 0/7, G2SR 1/3, G2All 0/8.
    stack_end on G2Sym / G2SB: plans carry A at EXACTLY B's top height (A bottom max +1..+6 mm above B top in most seeds)
    and slide it in from the side: A catches B's top edge ~45 mm off centre (B free: shoved ~25 mm; B static: A ends on
    the edge or never gets over).  The cost has no reason to rise above the goal height -> zero clearance at the edge.
  - NEW (general, planning-only): clearance margin on object-object contact geometry: B's collision box inflated by d mm in
    the planning model (fix_tasks `...Infl5/10`); arms G2SI5, G2SI10 (sym goal) and G2I5 (original goal), s0-9.
- 05:00 ALLEGRO MASS RAMP (fix-3 fallback a) ABSR = bar x100 for 160 its -> x10 middle stage 100 its -> true model
  (STAGE2_SIM, FFM 0.05): 5/10 solved at T (s4, 5, 6, 8, 9) vs 0-2/10 for every other arm (ABa 0/10, ABb 1/10).
  BUT persist_generic.py: all 5 are TRANSIENT (held metric 1.9-5.2, persist 1.1-7.2), like the FPJMR cube lifts.
  Queued: ABSRH (+ HELD_SEL=5) first, ABSR seeds 10-19 (unseen), ABSRC (+ FCAP 0.5 N stage 1), ABSR2 (RAMP_N 200);
  cube analogues KHR (stack) / FHR (lift): x100 -> x10 -> true.
- 04:55 grasped stack so far: G2B 2/10, G2Sym 2/8, G2SR 1/4, G2SB 0/6, G2Mu 0/10, G2All 0/10 (no fix-4 arm helps;
  planning friction x0.7 hurts).  Inflated-B arms (G2SI5 / G2SI10 / G2I5) running.
- 05:15 fix 1 FINAL: FHS (held lift + held objective + HELD_SEL=5) 6/20 HELD vs FPJMRH 1/20 held (FPJMR 16/20 at T, 0 held).
- 05:20 inflated-B grasped stack (G2SI5 0/2, G2SI10 0/2 so far): plans still bring A in at exactly B-top height (A bottom
  max +2.6..+6.5 mm) and end ~45 mm off centre with A's corner on B's top edge and B shoved; the margin does not create
  transit clearance.  Reading: once A rests on B's edge, sliding A to the centre drags the FREE B along (A-B friction),
  so A never centres; the plan has no reason to transit above B and then descend.  Queued G2SSB = static B + sym yaw
  (if it solves: B mobility is the remaining blocker of grasped stack).  ABSC05L (Allegro cap + 300-it stage 2) 3/9.
- 05:45 ABSRH (Allegro ramp + HELD_SEL=5): 0/7 held, and metric_T ~0.6 too: held selection discards the ramp's
  transient lifts (selection changes the search path, not just the report) and no held plan is found.  ABSC05L final 3/10.
  Inflated-B arms dropped (G2SI5 0/4, G2SI10 0/2, G2I5 0/1).

## Interpretation so far (05:45)
1. What "solved" meant: on cube lift AND on the Allegro bar, the solver's solves are last-step arrivals (lift / yank
   timed to meet the goal at t = T; the final commands are free because the servos lag).  Requiring the goal to HOLD
   (fix 1: held objective + held selection) turns 16/20 transient cube lifts into 6/20 held ones; on the Allegro ramp it
   turns 5/10 transient into 0/7.  Holding needs a stable squeeze, which the objective only rewards over the hold window.
2. Discovery vs conversion: an immovable planning object in the early first exploration (fix 2) makes the jaws straddle
   / the hand oppose on every task (stack 4/4, carry 4/4 vs 1/10; Allegro opposed 9/10 vs 0/10).  But a plan made against
   an immovable object presses hard (pressing is free), so at the switch to the true mass the real object is shoved and
   the contact geometry is lost.  Capping robot-object forces in that stage (FCAP) or starting stage 2 from the iterate
   barely helps (Allegro 0-2/10, cube 0/27); a MASS RAMP x100 -> x10 -> true does convert on Allegro (5/10 at T, transient).
3. Stack transport (from a grasp): carry 10/10 but stack 0-2/10 in every fix-4 arm.  The plan carries A at exactly the goal
   height (zero clearance), lands A's corner on B's edge ~45 mm off centre, and sliding A across B's top drags the free B
   (A-B friction).  Yaw symmetry, wrist-rotation effort, planning friction margin, inflated B: no effect; static B 0/7
   (non-sym) -- G2SSB (static + sym) running.

## Final results (09:55; session stopped ~05:50-09:48 by the usage limit -- resumes at 07:28 / 09:08 hit the limit too)
All CPU lines finished (101/101); 3 GPU lines were cut when the GPU allocation ended (ABSCK05 s9, ABSRHH s8-9, ABSL s6-9)
and were re-queued at 09:50 (job 7402319).  CPU slices released.
| fix | arm | result |
|---|---|---|
| 1 held objective + held selection, lift s0-19 | FHS | 6/20 HELD (FPJMRH 1/20 held; FPJMR 16/20 at T, 0 held) |
| 1 on the Allegro ramp | ABSRH / ABSRHH | 0/10 / 0/8 held (selection on the held metric loses the transient lifts) |
| 2 heavy early stage | KHV stack / FHV lift | 0/10 / 0/10 |
| 2 + force cap 0.5 N | KHC / KHCK stack, FHC lift | 0/10, 0/10, 0/10 |
| 2 + ramp heavy -> light M03 (+cap) | KHLR stack / FHLR lift | 0/10 / 3/10 |
| 2 + ramp heavy -> x10 | KHR stack / FHR lift | 0/10 / 0/10 |
| 2/3 Allegro heavy bar | ABSD 0/4, ABSK 1/10, ABSC05 2/10, ABSC2 1/10, ABSC02 0/10, ABSCK05 0/9, ABSC05L 3/10, ABSC05h10 2/10 | |
| 3 fb Allegro mass RAMP x100 -> x10 -> true | ABSR s0-19 / ABSR2 (200-it middle) / ABSRC (+cap) / ABSL (+LQR) | 8/20 (5/10 seen, 3/10 unseen) / 5/10 / 3/10 / 1/6 at T -- ALL TRANSIENT (persist_generic) |
| 4 grasped stack | G2B 2/10, G2Sym 2/10, G2SR 2/10, G2SB 0/10, G2SSB (static B + sym) 2/10, G2Mu 0/10, G2All 0/10, inflated B 0/8 | |
Readings:
- Cube stack: 0 in every full-task arm (KHV/KHC/KHCK/KHLR/KHR, 50 runs).  Grasped stack stays at 2/10 whatever the transport
  fix, INCLUDING static B + symmetric yaw (G2SSB 2/10): neither B mobility nor yaw is the blocker.  Remaining mechanism:
  plans transport A at exactly the goal height and land on B's edge; nothing in the objective asks for clearance.
- Allegro bar: the mass ramp is the first arm with real progress at T (8/20 vs 0-1/10 baselines, 3/10 on unseen seeds), but
  every solve is a last-step arrival; with held selection 0.  The bar is never in a stable pinch at the end.
- Cube lift: the heavy early stage (any variant) regresses lift (0-3/10 vs 16/20); keep the light-cube stage for lift.

## Round 2 (2026-11-28 ~10:50-, user back): ranked attacks -- results in results/cpu2, results/gpu2
Step 1 analyses:
- Allegro (scripts/allegro_end.py on ABSR solves s4/6/8): REAL PINCHES (thumb and two fingers at ~0 mm throughout) but the
  80 mm lift happens in the last ~6 steps (bar up to 0.8 m/s) and stops exactly at T with the wrist still moving
  (0.14-0.34 m/s): timing, not grasp.
- Grasped stack, static B + sym (G2SSB, stack_end): 2/10 solved (1 persists); 4/10 LOSE THE CUBE in transit (held 4-7
  steps, cube ends on the table), 2/10 land on B's edge (40-45 mm off), 2/10 hover misaligned (14-24 mm, 12-17 mm high).
- LPEC rounds already fire in grasped stack (3-17 biactive contacts incl. A-B) and every step makes the goal worse:
  stack attack 3 (LPEC at object-object contacts) is effectively already present and does not help -> its fallback
  (environment-contact cost during transport / release-on-B task) needs the user's OK; not built.
Step 2 (implemented): HOLD_ROBOT=s (hold_patch: hold window also charges actuated joint velocities, at-rest weights x40 x s)
and HELD_ROBOT=1 (driver: held metric = max over the window of metric + sum c qvel^2 of actuated joints).  Arms:
G2HR / G2SHR (grasped stack H / sym H, robot-rest hold + held selection), G2HS (held selection only), FHR2 (cube lift),
ABRR (Allegro ramp, robot-rest hold), ABRRL (same, 4 s horizon = AllegroBarLiftLongH), s0-19 for Allegro.
Step 3 (Allegro): multi-stage ramp (RAMP_MODEL=A,B,C, RAMP_N per stage; driver + support_patch generalised, backups in
results/*_pre_multiramp.py.bak): ABF (x100 -> x30 -> x10 -> x3 -> true, 50 its each) and ABFR (+ robot-rest hold).
- 11:50 first HELD solves (verified with persist_generic: held and persist < 0.005): G2SHR (grasped stack, sym yaw, robot-rest
  hold + held selection) 3/4 (s0, 5, 6); ABRR (Allegro ramp + robot-rest hold) 1/10 (s5); ABRRL (4 s horizon) 2/8 (s0, 5).
  G2HS (held selection only, non-sym) 0/3, G2HR (non-sym + robot rest) 0/1.  Queued full stack with the same goal:
  KSHR (light-cube recipe) and KHSHR (heavy -> x10 ramp), sym H + robot-rest hold + held selection, s0-9.
- 14:40 round 2 results (held = HELD_SEL key incl. robot rest < 0.01; at-T = metric_T < 0.01):
  | arm | held | at-T |
  |---|---|---|
  | G2SHR grasped stack, sym yaw, robot-rest hold + held sel | 3/10 (s0, 5, 6; s9 0.011) | 4/10 |
  | G2HR grasped stack, original yaw, robot-rest hold | 1/10 | 4/10 |
  | G2HS grasped stack, held selection only | 1/10 | 1/10 |
  | FHR2 cube lift, robot-rest hold (vs FHS 6/20 without robot rest) | 2/20 | 2/20 |
  | ABRR Allegro ramp x100 -> x10, robot-rest hold, 3 s | 2/20 | 2/20 |
  | ABRRL same, 4 s horizon | 2/20 | 2/20 |
  | ABF finer ramp (x100 -> 30 -> 10 -> 3), no hold | - | 3/10 (ABSR 5/10 same seeds) |
  | ABFR finer ramp + robot-rest hold | 2/10 | 2/10 |
  Readings: the robot-rest hold produces the first GENUINELY HELD Allegro solves (verified persist < 0.005) but only ~10%;
  the longer horizon and finer ramp add nothing.  Grasped stack: sym yaw + robot rest 3/10 held vs 1/10 without sym ->
  with a hold required, the 90-110 deg yaw turn matters.  Robot rest does NOT help cube lift (2/20 vs FHS 6/20).
  Full stack KSHR / KHSHR (sym H, robot-rest hold, light-cube vs heavy->x10 ramp): running (0/2, 0/1 so far).
- 15:10 full stack with the sym held goal + robot-rest hold + held selection: KSHR (light-cube recipe) 0/7, KHSHR (heavy ->
  x10 ramp) 0/1 so far; classify.py: ALL PUSH (A slid 144-300 mm along the table, never held): the push basin is
  unchanged.  With placement partly fixed from a grasp (G2SHR 3/10 held), discovery is again the blocker for full stack.
  Remaining KHSHR seeds still running (CPU slices until ~19:00).

## Round-2 conclusions (15:10)
- Held solves now exist on both hard tasks, but only from a grasp (stack) or at ~10% (Allegro).  Ingredients that work:
  robot-at-rest hold + held selection (Allegro, grasped stack), yaw goal modulo the cube's symmetry (grasped stack), the
  x100 -> x10 mass ramp in the first exploration (Allegro discovery).  Do NOT adopt robot rest for cube lift (6/20 -> 2/20).
- Not useful: finer mass ramp, longer Allegro horizon, LPEC at A-B contacts (already active, steps worsen the goal).
- Open: (1) full-stack discovery (push basin) -- the ramp / heavy stage finds straddles but loses them; (2) Allegro holds
  at ~10%: the pinch exists, the lift is a last-moment yank; (3) grasped stack 3/10: edge landing / grip loss remain.
