# Allegro: grasp stability, solve rate, harder tasks (unattended session 2026-11-30 09:00-17:00)

Picks up from handoff_2026-11-30_allegro/HANDOFF.md (dt-0.02 recipe scripts/alg_recipe.sh; pose-robust bar lift / push 10/20).
User asks: (1) more stable grasps, (2) higher solve rate, (3) harder tasks beyond lift.  Shared code stays in
handoff_2026-11-30_allegro/scripts (clean_tasks.py, tool_fast.sh, alg_recipe.sh, robust_table.py); this folder: results + new scripts.

## Log
- 09:15 gallery updated (https://claude.ai/artifact/SFT7XXuW2qW3hxAvoqRoMu, v2: 12 new GIFs at dt and dt/2).
- 09:30 clean_tasks.py: AllegroBBarShelf<40|20>(H, Heavy): pick the bar, carry it ~10-14 cm and place it on a fixed shelf (top 4 cm,
  centre x 0.22; same geometry every seed), at rest; witness 0.0001 (s0, s1) at dt 0.02.  dt-0.02 held-tool USE variants
  AllegroSpatulaFlip/Hammer/Screwdriver/EraserWipeT20H (horizon 300 / 240).
- 09:40 GPUs: pace-grade, 2 x ice-bw-gpu RTX PRO 6000 (4 h, 12 cores; 8 h requests sat behind a reservation -> 4 h fits) and
  1 x ice-gpu H100 (8 h, 10 cores).  gres gpu:1 on ice-gpu landed on an AMD MI210 -> always name the type.  coe-grade submit limit hit.
- 09:45 wave 1 (alg_recipe.sh: ABRFS + VGUARD, quick, dt 0.02): SHELF20N s0-9, PEN20N s6-13, SPT20N s0-5, HAM20N s0-5, SDT20N s0-5.
- damp_test.py (offline): replays robust plans with contact solref dampratio 1 / 3 / 10 (true-law HC damping = 0.1 x MuJoCo's) --
  is the at-rest vibration at the finer step an under-damped contact?
- 09:55 damp_test (results in log): contact damping is NOT the vibration cause.  DR3 at dt/2: vel part ~unchanged (bar s7 0.046 vs 0.045,
  push s9 0.076 vs 0.081), and it breaks BB20N s5 even at dt; DR10 breaks most plans at their own dt (pose 0.7-1.5).  The dt/2 vel parts
  are small (0.01-0.08 = a few cm/s): residual settling of hand + object at the end.  -> test a longer hold window: BB20K10 =
  AllegroBBarLift20H s0-9 with HOLD_K=10, HELD_SEL=10 (goal + robot rest held over the last 10 stages instead of 5), on the H100.
- 10:05 BRT20N (held-brush sweep) failure: s1 brush held 45/53 sampled steps, crumbs pushed 4-5 cm of ~16 cm, brush never lifted at the end (18 vs 65 mm); s5 lifts the brush without a grasp.  Long stroke in a 260-step horizon.
- 10:10 SHELF20N GPU OOM at MEMFRAC 0.3 (29 GB) beside PEN20N on the Blackwell -> relaunched at 0.45.
- 10:12 SPT20N OOM (9.2 GB allocation over the 29 GB cap, horizon 300) -> relaunched at MEMFRAC 0.6.  Long-horizon (300-step) tasks need >= ~0.5 of a 96 GB card.
- 10:50 BB20K10 (HOLD_K 10) 7/10 coarse (s0, 2?, 3, 4, 5, 6, 8, 9 -- s3 newly solved vs BB20N), robustness scoring vs BB20N running
  (results/k10_vs_k5.txt).  SDT20N (screwdriver turn, held) s0 0.73 (from 2.72), s1 2.64.
- 10:50 SDL20RF = pose polish from SDL20N plans on s0 (coarse solve, not pose-robust), s5, s8 (near 0.033 / 0.034), s9 (0.588): does
  the polish also convert near misses?
- 11:00 STABILITY FIX FOUND (results/k10_vs_k5.txt): HOLD_K=10 (+ HELD_SEL=10) on AllegroBBarLift20H s0-9: coarse 8, POSE-robust 4 (+s5
  0.010), REST-robust (task metric incl. at-rest velocities, replayed at dt/2) 4 (s3 0.007, s4 0.004, s6 0.008, s8 0.007; s5 0.014)
  vs HOLD_K 5 (BB20N): coarse 6, pose-robust 4, REST-robust 0.  The vibration was residual settling at the end; a longer held window
  makes the plan settle earlier and stay still.  -> adopt HOLD_K=10 HELD_SEL=10 in the recipe; confirm on push + lift s10-19.
- 11:15 launched on 7430106 (bw): BBP20K10 (push, HOLD_K 10 recipe, s0-9) and BB20K10 s10-19 (lift confirmation).
- 11:25 HAM20N (hammer, held) s0, s1 = do-nothing (0.406); SDT20N (screwdriver turn, held) 0/4 (s0 0.73, others ~2.5-2.7): killed both.
  SHELF20N s0 0.730 (from 3.18).  Launched BB20K10RF (K10 + pose polish from BB20K10 plans s0, 2, 9; H100) and SHELF20K10 (shelf, K10).
- 11:30 SHELF20N s0 = PUSH BASIN (like the cube stack): bar shoved along the table to x 134-145 mm by k40, resting against the shelf's side face (edge at 160 mm), never lifted; pushing removes ~77% of the start cost (xy dominates: 0.173^2 x 100 of 3.18).  If SHELF20K10 also pushes, the shelf needs a z-dominant layout (taller, closer shelf) -- the PACE cube-stack lesson.
- 11:40 AllegroBBarShelfT<k> (tall close shelf, z-dominant: top 8 cm, near edge x 0.14, xy weight 25): witness 0.0001 s0/s1.  Killed SHELF20N (push basin), launched SHELFT20 (K10 recipe, s0-9) on 7429129.
- 11:45 7430107 (bw) up: PENK10 (pen + held pen, K10, s0-5) and SPLK10 (spatula lift, K10, s0-9).
- 12:05 SDL20RF (pose polish of the dt-0.02 screwdriver lift): s0 converted (0.0061 / pose 0.0051), s8 near-miss CONVERTED (0.034 -> 0.0054),
  s5 0.065, s9 do-nothing.  => dt-0.02 screwdriver lift POSE-robust 5/10 (s0, 1, 3, 7, 8) vs 0/10 at dt 0.04.
  BB20K10RF s0 0.254, s2 0.0108 (from pose 0.667).  SPT20N (spatula FLIP + held spatula) s0 0.25 (from 2.04).  PEN20N s6 0.041.
  Launched SPL20RF (pose polish of SPL20N s3, 4, 5, 6, 7; HOLD_K 5 as the source plans).
- 12:10 SPT20N s0 (spatula FLIP + held spatula, 0.24): GENUINE held-tool flip -- spatula held 49/51 sampled steps (max 0.9 m/s) and ends at its goal height (70 mm); toast flipped and placed within 9 mm of the target; the residual is the toast's yaw after the flip (~29 deg off; quaternion weight 1).  The flip works, the final yaw alignment does not.
- 11:40 extra bw GPUs 7431167/8: BBP20K10 s10-19, PENK10 s6-11, SPTK10 (spatula flip, K10, s0-5).  SHELF20K10 s0 0.80; SHELFT20 s0 0.588.
- 11:50 SHELFT20 s0 (tall close shelf): the plan GRASPS AND LIFTS the bar (z 52-67 mm) and carries it toward the shelf, but stalls at
  x ~86-88 mm below the shelf top (80 mm): moving further in x at that height hits the shelf's side -- the go-around-the-obstacle local
  minimum (lift higher first, then over).  The z-dominant layout moved it out of the push basin into the lift-carry basin.  SHELF20K10 s0
  (old layout) still pushes into the shelf face (x 140 mm).
- 11:50 PEN20N s8 SOLVED 0.0069 (CPU 0.0028), GENUINE: pen held 286/301 steps, pins 11.1-11.9 mm of 12, pen held at 63 mm (goal 66),
  max 0.87 m/s.  Pen (held) so far 2/14 (s4, s8) + s6 0.041.
- 12:20 SPL20RF done (see rows): s7 converted (0.006).  SPLK10 s1 SOLVED (missed at K5).  Launched BRLK10 (brush lift, K10, s0-9) on the H100.
- 12:25 SHELF20K10 0/2 (0.80, 0.74; push basin) -> killed; launched SDLK10 (screwdriver lift, K10, s0-9) on 7429130.  BBP20K10 s2 0.81 (K5 solved it).
- 12:35 COARSE-TO-FINE in time (C2F): dt-0.04 BBN lift plans (s0-29) upsampled x2 (controls held) -> FROM_US for the dt-0.02 K10 recipe, s0-19 (H100).  Compare coarse / robust rate with BB20K10 (from scratch).
- 12:30 C2F lift s0-9: 7/10 (s0 in 60 its, s4 in 5 its / 3 s; s3 0.015, s9 0.012) vs BB20K10 (scratch) 8/10.  SHELFT20 0/5 (0.19-1.0; lift-carry
  stalls below the shelf top) and SPT20N 0/5 killed.  (user) C2F for push + tool lifts: launched C2FP (push, from BBPN), C2FSD (screwdriver
  lift, from SDLN), C2FSP (spatula lift, from SPLN), all s0-9 with the K10 recipe.
- 12:50 gallery v3 (https://claude.ai/artifact/SFT7XXuW2qW3hxAvoqRoMu): 8 afternoon GIFs (results/gifs: pen s8, spatula flip s0, tall shelf s1, C2F lift s4, K10 lift s4 at dt and dt/2, polished screwdriver lift s8 at dt/2, brush lift K10 s0).  C2F lift s10 miss, s11 in 42 its (9 s); PEN20N s11 0.324.
- 13:00 BB20K10 all 20 seeds (results/k10_c2f_robust.txt): coarse 12/20, pose-robust 4, REST-robust 4 (s3, 4, 6, 8; s10-19 add coarse solves but
  no robust ones).  C2F (s0-11): coarse 8/12, pose 3, rest 1 -> C2F inherits the dt-0.04 endings: fast, not steadier.
  Launched BB20K10RR = REST polish (JUDGE_FINE=2 + JUDGE_FINE_ROBOT=0: fine key = held task metric incl. at-rest velocities) from
  BB20K10 plans s0, 2, 5, 10, 11, 15, 16.
- 13:15 (user) the spatula-flip GIF is NONPHYSICAL: the toast collides with the table only through 3 mid-plane spheres (r 8 mm); its slab
  (8 x 8 x 1.6 cm) has no collision.  SPT20N s0: toast spins up to 29 rad/s around the spheres, slab corners 28 mm inside the table for 9
  steps (k130-139).  => SPT20N s0 is an exploit, not a flip.  Fix: AllegroSpatulaFlipST* (clean_tasks.py): the toast slab also collides
  with the table plane (TABLE_BIT; 4 plane-box contacts); witness 0.0125 (was 0.0011), stable at rest.  Scan of all tool tasks (visible
  solid geoms that do not touch the table): toast slab = the only large one (pen barrel / brush handle are covered by their capsule end
  caps; screwdriver handle by larger end spheres; eraser posts, spatula neck small).  Killed SPTK10 (old toast), launched SPSTK10
  (solid toast, K10, s0-5).
- 13:40 scripts/sink_screen.py (deepest point of any visible solid geom of a free body below the table, per stored plan; MAXM = metric cutoff):
  all 87 solves / near misses (metric < 0.05) of both sessions' arms pass (deepest -3.8 mm, normal compliance), incl. pen s4 / s8 (-0.1 mm).
  Validated on the hollow-toast spatula flips: SPT20N s0 / s1 / s2 SINK the toast 28.5 / 38.3 / 23.0 mm -> the old spatula-flip "progress"
  was mostly this exploit.  Use sink_screen.py next to VGUARD on every new task.
- 13:10 K10 is TASK-DEPENDENT: bar lift stability up, rate same; push 6/10 (K5 7/10) ; but SDLK10 (screwdriver lift) 0/4 on seeds K5 solved 3,
  PENK10 0/6 (K5 2/14, incl. s8 which K10 misses) -> the longer settle-and-hold makes the harder grasps harder to FIND.  C2F: lift 11/20 (K10
  scratch 12/20), tools worse (C2FSD 1/5, C2FSP 1/2, C2FP 0/1) -> not adopted.  Killed PENK10, SDLK10.
  NEW 2-stage: discover with K5, then STABILIZE = restart from the K5 solve with K10 (alg_recipe default) + JUDGE_FINE=2 JUDGE_FINE_ROBOT=0
  (fine key = held task metric incl. at-rest velocities).  K5K10L (BB20N solves s0, 2, 4, 5, 7, 9, 10, 11, 12, 15, 17, 18; H100), K5K10SD
  (SDL20N solves s0, 1, 3, 7).
- 13:15 K5K10P (stabilize the 14 BBP20N push solves) on 7431167.
- 13:25 BRLK10 final 1/10 (s0; s7 0.030) = K5's rate.  Launched PEN20N s14-19 (K5) on the H100.
- 14:05 C2FP (push C2F) 0/4 and BB20K10RR (rest polish from K10 plans) 0/7 (best 0.027) -> killed.  K5K10L s4 REST-robust (0.003 / 0.0024);
  K5K10P s2 REST-robust (0.0091).  Launched SPSTK5 (solid-toast flip, K5, s0-6) and ERT20N (eraser wipe + held eraser, K5, s0-5).

14:0x SPATULA FLIP IS A TRUE-LAW BLOW-UP, NOT A FLIP (user: toast clips into the table and gets launched).
  1. SolidToast (13:15) was a no-op: editing model.geom_contype after compile is silently ignored (no MuJoCo or true-law contact).
     Fixed: the slab is added to table_contacts.ADD while the base model compiles -> renamed AllegroSpatulaFlipSS* (avoid caches).
     Tilted drops of the toast: old model sinks 38-41 mm, SS 0.0 mm.
  2. But the SPSTK10 s0 plan still drives a corner 25 mm down on the SS model: step 193 toast and spatula both AT REST, blade resting
     on the toast's edge sphere toast_l (dist 0); one finger command moves 0.025 -> next step the toast has |w| 44 rad/s (linear
     0.55 m/s, so VGUARD's 3 m/s cap misses it) and its corner is 25 mm in the table.  At dt/4 the same controls: no flip, no sink.
     -> a one-step stiff-contact blow-up on the light, low-inertia toast (30 g; effective mass at the 4 cm lever ~1/4 of 30 g).
  3. New opt-in guard VG_W (rad/s cap on free-body angular speed; default inf; export key unchanged when unset).  sink_screen.py
     also reports |w| max and the 1-step spin-up (results/spin_screen.txt over all solves of both sessions).
  4. SPSTK5/10 killed (invalid model).  Relaunched SSK5 / SSK10 (AllegroSpatulaFlipSST20H, VG_W=25) on 7431168.
  5. Spin screen (results/spin_screen.txt, 188 solves/near misses metric < 0.05, both sessions): every bar/screwdriver/spatula-lift/
     pen/brush plan peaks at |w| <= 13.8 rad/s (medians 5-8), one-step spin-up <= 10.7.  Nothing near the 44 rad/s toast blow-up, so
     no other counted result is this exploit, and VG_W=25 would not reject any of them.  Only SINKS: old AllegroBarLiftH (pre-
     backstop bar, known; 4 rows).  Recommend VG_W=25 with VGUARD (left opt-in: changes the export key -> one recompile per task).
  C2FSP final (spatula lift, coarse-to-fine, s0-9): 2/10 coarse (s1 0.007, s2 0.0088; s9 0.029) vs SPL20N scratch 5/10 -> C2F not adopted for tools.
  K5K10L final (lift, stabilize polish K5 plan -> HOLD_K 10 + fine judge w/o robot term, 12 seeds = BB20N non-rest-robust): 3/12
    rest-robust at dt/2 (s4 0.002, s12 0.009, s18 0.006); s9 0.013, s17 0.030 near.  K5K10P 1/4 so far (s2), K5K10SD 1/4 (s3 0.006).
  BBP20K10 (push, HOLD_K 10 from scratch) s0-18: coarse 9/19 (s0-9 6-7/10; s10-18 only s11, s12) vs BBP20N K5 14/20.
  PEN20N s6-16 1/11 coarse (s8); total pen 2/17 (s4, s8).  ERT20N: no rows yet.
  BBP20K10 final (push, HOLD_K 10 from scratch, s0-19): coarse 10/20 but POSE-robust 1/20 and rest-robust 1/20 (s8; s6 0.013,
    s9 0.013 near) vs BBP20N (K5) coarse 14/20, pose-robust 7/20 (+3 by pose polish).  -> push recipe stays K5 (+ pose polish, then
    the K10 stabilize polish only for rest).  K10 is a lift-specific gain.
  PEN20N s17 0.217 (pen 2/18).

15:xx STEP-DOUBLING LOCAL-ERROR TEST (user: is there a framework behind the changes?  Frame = specification / model validity /
  consistency under refinement; proposal = one a-posteriori model-error estimate instead of ad-hoc guards).  scripts/step_doubling.py:
  at every visited state of a stored plan, one dt step vs two dt/2 steps of the refined model (robust_table.fine, same command);
  per-step pose error (mm, |dp| + 50 mm |dtheta|, worst free body), velocity error (m/s, |dv| + 0.05 |dw|), robot joint errors; labels =
  dt/2 open-loop replay (pose / rest held metric, as robust_table).  scripts/sd_analyse.py: AUC of each feature for non-robust vs robust
  coarse solves (overall + per task family), Spearman with the dt/2 metric, exploit plans' percentiles.
  Smoke: toast blow-up plan ep_max 200 mm / ev_max 20 m/s vs rest-robust bar lift s4 4 mm / 0.21 m/s; coarse step reproduces the stored
  rollout to 1e-11.  Full run: 8 CPU processes, all plans with metric < 0.05 of both sessions + SPT20N s0-2, SPSTK10 s0 (results/sd/p*.jsonl).
  PEN20N final s0-19: 2/20 (s4, s8); s6 0.041, s18 0.112, rest 0.17-0.47.
  RESULT 1 (results/sd/analysis.txt; 197 plans, 138 coarse solves, refined model = robust_table.fine = dt/2 WITH contact tc 2 dt/2):
  - Exploits: ev_max of the 4 toast exploits at the 95-100th percentile of the solves (SPSTK10 20 m/s = max).  A 1.5 m/s cap flags 3/4
    but also rejects 3 of 138 solves (1 pose-robust).
  - Robustness prediction is WEAK: pose-robust AUC 0.60-0.68 overall (per family 0.4-0.87); rest-robust better from the HOLD-PHASE
    errors (ep_tail_max 0.84, ev_tail_max 0.79, push eqd_tail 0.92 on only 12 rest-robust plans).  Spearman with log dt/2 pose metric
    rho 0.3-0.38 (coarse metric itself rho 0.04).  Worst steps sit early (median 9% of the horizon = first contacts).
  - WHY the big errors in genuine solves (SPL20N s0 k93 spatula 186 rad/s; BBN s23 k73 bar 24 rad/s; bodies resting at dist ~0):
    halving dt also stiffens contact (REFSAFE tc = 2 dt -> ~4x stiffness).  With tc PINNED at 2 dt_coarse the same steps agree
    (0.06 / 0.09 rad/s).  => our "refinement" conflates time-step refinement with a contact-STIFFNESS change, and the stiffer model
    kicks light bodies at resting contacts.  The dt/2 "robustness" labels themselves carry this confound.
  Running PIN_TC=1 (pure time refinement in the step-doubling; labels unchanged) -> results/sd_pin/.
  RESULT 2 (results/sd_pin/analysis.txt, PIN_TC=1 = pure time refinement): AUCs ~unchanged (pose 0.61-0.69, rest hold-phase 0.80-0.83)
  -> the stiffness confound is NOT why local error predicts robustness poorly.
  CORRECTION: the toast plan in both runs was replayed on AllegroSpatulaFlipT20H (no slab collision), where it does not blow up.  On the
  SS model (slab collides): replay k193->k194 toast |w| 0.04 -> 51 rad/s; one-step checks: coarse 51 vs two half steps 0.02 (ev 3.3 m/s)
  in BOTH versions; the coupled version also flags k192 (the stiffer refined model kicks first).  So pinned step doubling localises the
  blow-up to the exact step.  Mechanism: blade - toast_l (edge sphere) contact pushes the toast while its slab rests on the table
  (pivot): without toast_l's blade contact 0.02 rad/s; without the toast spheres' table contact 7.7 rad/s.  The hollow toast (T20H) does
  not blow up from this state; the SOLID slab enables this exploit (VG_W catches it).
  Remaining outliers in genuine solves (pinned ev 3-23 m/s: BB20K10 s16 k9, SDLN s4 k14, SPL20N s0 k133, SPLK10 s1 k140): ALL are the
  REFINED (dt/2, pinned tc) stepper blowing up (|w| 33-413 rad/s) while the coarse step is calm.  => the dt/2 true law is not uniformly
  better behaved; some "not robust at dt/2" verdicts may be the certifier's own blow-ups.  A directional detector (flag only coarse-side
  kicks) is the usable form; the robustness labels need a blow-up check of their own.
  RESULT 3 (results/cert/summary.txt; scripts/certifier_blowups.py): of 138 coarse solves, 55 pose-robust at dt/2, 83 not.  dt/2 replay
  blows up (free body |w| > 25 rad/s while the coarse rollout stays < 25) in 11 of the 83 non-robust (2 diverge to NaN), 0 of the 55
  robust.  Even counting all 11 as 'unknown', pose-robust 55/127 = 43% vs 55/138 = 40%: the certifier problem is real but small; most
  non-robust verdicts are not blow-ups.  Non-robust replays are generally livelier at dt/2 (|w| median 10 vs 6.9, p90 27 vs 11 rad/s)
  with identical coarse rollouts (6.4 vs 6.2) -> the grasp loses the object at the finer step, it is not a certifier artefact.  Caveat: a
  dt/2 'blow-up' can also be a marginal grasp failing violently; separating the two needs a third resolution (dt/4).
  SSK5 s2 1.249 -> solid-toast flip 0/6 (K5 3, K10 3).
  15:36 allocations ended.  K5K10P final 4/14 rest-robust (s2, 13, 18, 19 0.0058); SSK5/SSK10 s3 1.31 / 1.01 -> solid-toast flip 0/8.

## 15:45 framework tests (user: do 1-4 in order of fruitfulness -> 2, 3, 1, 4)
TEST 3 (stall diagnosis, scripts/stall_diag.py, results/grad/stall_*.txt): NO stalled plan ever touches its target.
  - eraser (all seeds 0.2053): eraser KNOCKED OVER on its side (up-axis z 0) -> body origin 24 -> 58 mm satisfies most of the "tool
    5 cm up" end term (0.25 -> 0.025) with NO grasp (nearest finger 18-28 mm); 6 ink terms untouched (6 x 0.030).  = spec loophole +
    untouched targets.  The end condition checks the tool ORIGIN height, not orientation / that it is held.
  - pen s12 (0.216 cluster) and spatula flip SS s0: tool HELD at its goal pose (tool term 0.25 -> 0.000); pins / toast untouched.
  - pen s7 (0.46 cluster), hammer s0: tool never grasped (pen pushed on the table; hammer untouched), targets untouched.
  - brush sweep s1: brush held low, never lifted; crumbs 4-5 of 16 cm.
  - screwdriver turn s0: driver carried to the screw, STRIKES the posts (k150-175: screw 0.85 rad), then dropped 200 mm away; screw
    0.97 / 1.57 rad.  Only the driver can touch the screw (genuine tool use, by whacking).
  => the held-tool end term is the easy, strong signal; the optimizer satisfies it (or a loophole of it) and stops where the target has
     no signal.
TEST 2 (signal reach at the search start, zero controls, scripts/grad_reach.py, results/grad/*.log): max |dJ_group / d command| over
  actuator x time-third directions, smoothing x160 / x10 / x1:
  tool: bar 0.31/0.0015/0.00016 (bar lift SOLVES with this), hammer 0.16/0.0013/0.00013, pen 21/14/1.2, eraser 10/0.014/0.00014.
  targets: nail 0.016/8e-6/8e-8; pins ~1/0.06/0.001; ink ~2.5/0.006/1e-5; toast 52/0.05; debris ~200/0.6/0.002; screw 480/49/1.1.
  Target signals fall faster with the anneal than tool signals (nail/hammer ratio 0.1 -> 0.006 -> 0.0006).  x160 numbers are partly
  smoothing artefacts (objects drift under zero control: spatula J 6161 at x160 vs 571 at x10).  Stalled-plan points: pending.
TEST 1 (ensemble polish) code: lfddp_v_dump_rs.py ENS_MU=f (low-friction member at the planning dt; key = worst of coarse, JUDGE_FINE
  dt/n (+JF_TC=1 = tc pinned), low friction); row ens_mu_goal.  Launched ENSL (lift, the 12 K5K10L seeds) and ENSP (push, the 14 K5K10P
  seeds) on H100 7437415: HOLD_K 5 (NOT 10) + JUDGE_FINE=2 JF_TC=1 JUDGE_FINE_ROBOT=0 ENS_MU=0.7 VG_W=25 FROM_US=<BB20N / BBP20N plans>.
  Compare with K5K10L 3/12, K5K10P 4/14 (rest-robust at dt/2).
TEST 4 code: clean_tasks.py AllegroBBarShelfT20H{Ghost,Soft50,Soft10} (+Heavy100/10).  Ghost: bar falls through; Soft50/10 barely softer
  than the true shelf (bar rests at 95.6 / 96.0 vs 96.0 mm: tc does not soften the true law much) -> effectively ghost -> solid.  Waiting
  for a GPU (pace-grade GPU-minute cap; coe-ice would start tomorrow; coe-grade at submit limit).
TEST 2 at the STALLED plans (x1 smoothing; target dJ vs tool dJ): hammer nail 2e-5 (motion 1e-8) vs 0.059 = NO REACH; eraser ink ~0.01
  vs 0.46 = weak (+ loophole); pen held s12 pins ~0.9 vs pen 1.3e4 (pen motion sensitivity 810/unit: ill-conditioned held-pen term
  drowns the pins); spatula toast 2.4 vs 0.016 (signal there, toast motion 8e-4: a flip is a large non-local rotation); brush debris
  15-56 vs 5.7 = STRONG (stall not a signal problem); screwdriver screw 540 vs 3000 = strong (conflict: turn vs hold-at-end).
  Calibration: push puck at zero controls 12 / 0.003 / 4e-5 (decays like the nail) and push solves 14/20.
  => signal reach is NOT a single explanation: hammer = reach; pen = conditioning; spatula = non-local motion; eraser = weak + loophole;
     brush / screwdriver = something else (term conflict / horizon).  The shared factor is the held-tool END term: an easy, strong,
     gameable signal that the optimizer satisfies first.

16:40 HELD-TOOL END CONDITION FIXED (user: "fix it so it can't be gamed").
  Old: tool ORIGIN z = start + 5 cm (weight 100) + at rest.  Gamed by tipping (eraser), by holding the tool steeply with its tip on the
  table (pen s8: 1.2 N table force on the pen tip at the end -- s8 is NOT a genuine solve; pen = 1/20, s4), or by dropping (screwdriver).
  New (scripts held_check.py + lfddp_v_dump_rs.py HGUARD=1 + tasks' HELD_TOOL): held = over the end window (HELD_SEL steps) the total
  true-law contact force on the tool from every NON-ROBOT body <= HG_F (0.02 N).  Offline check: genuine held 0.0000 N (pen s4, pen s12,
  bar lift s4); gamed 0.056 (eraser on its side), 0.12 (driver on the table), 1.2 N (pen tip on the table).  Violation = + VG_PEN; rows
  held_force / held_ok.  Shelf tasks: HELD_TOOL None (the bar must rest on the shelf).
  Cost layer: <task>A variants (AllegroPenBoardT20HA, ...EraserWipeT20HA, ...SpatulaFlipSST20HA, Hammer, Screwdriver, BrushSweep; +Heavy)
  add the tool's start ATTITUDE as goal (quat weight 0.5): the knocked-over eraser plan now scores 0.46 > do-nothing 0.43 (was 0.205).
  ERTA launched (eraser wipe A + HGUARD, K5, s0-5) on 7437415.
  ENSL so far: s0 0.429 (K5K10L 0.264), s2 0.651 (0.889), s4 0.014 (K5K10L passed 0.003) -> not better so far.

17:55 (user reconnected).  TEST 1 RESULT (ensemble polish = worst of coarse / dt/2 tc-pinned / friction x0.7, HOLD_K 5, from the same K5
  plans as the stabilize polish): lift ENSL rest-robust (standard dt/2 label) 2/12 (s7, s17) vs K5K10L 3/12 (s4, s12, s18); pose 3/12.
  Push ENSP 0/10 so far (best s9 0.024, s4 0.030) vs K5K10P 4/14.  => one worst-case key in the ACCEPTANCE does not replace the
  K10 hold / separate polishes; settling does not "fall out" of the ensemble.  Falsified in this form (key-only robustness: the
  descent still sees only the nominal model).
  ERTA (eraser A + HGUARD, K5, s0-5): 0/6, NO gaming: s0-4 held_force 0.000 (eraser held in the air) at 0.27-0.45 (inks untouched =
  the hold-and-stop pattern); s5 knocked over -> held_force 0.057 -> penalized (10.3).  The guard works in the driver.
  Idle GPUs found running (7437416 H100 15 min, 7437417 bw 1 h): launched SHGH (test 4: tall shelf, plan on GHOST shelf x100 -> Soft50
  x10 -> true; K10 recipe; s0-9; baseline SHELFT20 0/5) on 7437416 and PENA (pen A + HGUARD, K5, s0-9) on 7437417.

20:35 TEST 4 RESULT (SHGH, ghost -> soft -> true tall shelf, K10, s0-9): 0/10 solved, but 4/10 lift the bar ABOVE the shelf top (s0, 4,
  5, 9: z 82-104 mm at x 112-142; best s5 0.073, bar 104 mm at x 142 = the near edge) vs baseline SHELFT20 0/5 none above the top.
  Same seeds 0-4: 0.22/0.77/0.79/0.75/0.30 vs 0.59/0.19/0.74/0.52/1.0 (mixed); the rest push along the table.
  PENA (pen A + HGUARD) s0-8: 1 solve (s0), s6 0.043, s1 0.079; s3, s8 lean on the table -> rejected (0.062 N).
20:45 SHELF-EDGE STALL DIAGNOSIS (user).  SHGH s5 at the end: bar 103 mm (above the 80-mm top, touching the edge 0.4 mm), fingers
  grip it from the side and HANG BELOW it (lowest fingertip 30 mm); mf / ff tips 0.3 / 0.5 mm from the shelf's FRONT FACE.  No wrist
  joint near a limit (wx 0.087 of 0.4).  Hypothesis: the HAND, not the bar, is blocked -- the ghost phase let the fingers through the
  shelf, so the chosen grasp hangs them under the bar.  Causal test on 7437416, restart from the SHGH plans s0, 4, 5, 9 (K10, cap 1500):
  SHNF = shelf collides with the bar but not the fingertips (AllegroBBarShelfT20HNF); SHCT = control, true shelf.
21:15 shelf-edge partial: control SHCT (restart, true shelf) 0/4 (0.171/0.160/0.064/0.150; s5 bar 102 mm at x 142).  SHNF (fingers
  pass through the shelf) s0 0.092: bar AT goal height 95 mm but x 130 (6 cm short) -> the fingers are not the (only) block;
  s4 0.72 (fell back).  Remaining error on SHNF s0 is xy: 25 * 0.06^2 = 0.09 = nearly all of it -> weak xy pull near the shelf?
21:25 weighting test SHW (user): AllegroBBarShelfT20HW = planning xy weight 25 -> 100 (Qf x40), success metric unchanged;
  restart from SHGH s0, 4, 5, 9 like SHCT (control).  On 7437416 next to SHNF.
21:40 SHNF final (fingers pass through the shelf, restart from SHGH s0, 4, 5, 9): 0/4 (0.164 / 0.763 / 0.100 / 0.118) vs control SHCT
  0/4 (0.171 / 0.160 / 0.074 / 0.150).  Bars end at x 126-148 (s5 100 mm at x 148, s0 95 mm at x 130), 4-6 cm short of 190, same as
  the control (s5 x 142).  => the hanging fingers are NOT what stops the bar.  Pending: weighting test SHW.
22:00 SHW final (planning xy weight 100, restart): 0/4 (0.183 / 0.290 / 0.070 / 0.112) = control.  Weighting is NOT the cause.
  Scripted wrist probe on SHCT s5 (true shelf): wrist +1..6 cm in x does not move the bar (x 138-142), bar + fingertips touching the
  shelf; on SHNF s5 the bar CAN be pushed to x 176-214 but pivots in the grip.
22:15 CAUSE FOUND: in EVERY stalled shelf plan the bar is held TILTED 11-50 deg; its lowest point is 27-70 mm (below the 80-mm top)
  even with the centre at / above the 95-mm goal height (SHGH s5 103 mm, 22 deg, lowest 62; SHW s9 100 mm, 50 deg, lowest 31; SHCT s4
  43 deg, lowest 27; baseline s1 69 deg, lowest 0).  The tilted bar's lower end hits the shelf face.  The shelf goal scores the bar
  CENTRE only (w_rot 0), so nothing rewards levelling the bar before crossing -- the same origin-vs-lowest-point specification flaw as
  the held-tool condition.  The ghost phase cannot teach levelling (a tilted bar passes through the ghost shelf).
  Test SHL: AllegroBBarShelfT20HL = planning cost + the bar's start (flat) attitude, quat weight 5; success metric unchanged; restart
  from SHGH s0, 4, 5, 9 (like SHCT / SHW / SHNF) on 7437416.
22:10 SHL s0 0.195 (control 0.171): bar still tilted 28 deg at the end (control 31) -- a restart from a tilted grip does not level it
  (would need a re-grasp).  Launched SHLG: levelling cost from SCRATCH with the ghost -> soft -> true ramp (as SHGH), s0-9, on 7437416.
22:35 SHL final (levelling cost, restart from SHGH): 0/4 (0.195 / 0.298 / 0.095 / 0.206) vs control 0/4; bars end at the SAME tilts as the start plans (22-28 deg; s5 103 mm, 22 deg, lowest 62) -> the restart keeps the tilted grip.  SHLG (from scratch) running.
22:55 SHLG (levelling cost from scratch + ghost ramp) s0-7: 0/8, but s0 / s5 hold the bar LEVEL (0 / 2 deg; lowest point 80 / 81 mm =
  resting on the shelf top) at x 131 / 127 (5-6 cm short; s0 0.092 = the xy term); others push basin.  Levelling fixes the face block;
  the remaining stall is the xy slide on the shelf top.  Launched SHLW = levelling + planning xy weight 100, from scratch, s0-9.
23:25 SHLG s0 / s8 (level bars) probe: the bar is CRADLED from below (gripping tips 21-25 mm under the bar centre) and those tips touch
  the shelf top / edge; pushing the wrist +2..5 cm breaks the cradle (metric 3.5-14).  The underhand grasp, chosen at the lift-off from
  the table, cannot set the bar onto the shelf; placing needs another grasp type (discovery-level, like the cube stack).
  SHLW (level + xy 100) s0 0.154: level (3 deg) at x 121 -> xy weight not the limit.
23:35 (user: option 1) PLACED condition: held_check.support_mask(..., robot=True) + lfddp_v_dump_rs.py PGUARD=1 (tasks' PLACED_OBJ;
  AllegroBBarShelf / ShelfT = 'cbar'): robot -> bar force over the end window <= 0.02 N.  Offline: scripted witness (releases on the
  shelf) 0.0000 N, metric 0.0001 = passes; SHLG s0 / s8 cradles 2.28 / 0.36 N = rejected; bar lift (held) 5.5 N.
  Launched SHP = levelling (L) from scratch + ghost ramp + PGUARD=1, K10, s0-9, on 7437416.
00:20 (12-01) SHP final (levelling from scratch + ghost ramp + PGUARD placed check): 0/10, ALL 0.73-0.90 with robot force ~0 = the bar
  left on the TABLE (push-basin values); the cradled near-placements of SHLG (0.09-0.15) are now rejected and nothing replaces them.
  => the check works (no held-in-place "near solves"), but releasing onto the shelf is never discovered: the cost has no term that
  makes letting go pay before the bar is already resting on the shelf -- a discovery problem (grasp change + release), not a spec one.
  SHLW final (levelling + xy 100): 0/10, best s5 0.091, s0 0.154 -> no better than SHLG.
