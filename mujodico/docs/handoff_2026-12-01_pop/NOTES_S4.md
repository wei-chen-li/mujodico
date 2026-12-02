# S4 log: tool chains (multi-body abstract model), 2026-12-02

Goal: AllegroSpatulaFlipT20H, AllegroPenBoardT20H, AllegroBrushSweepT20H s0-3 (baseline automated pipeline 0/4 each;
rest metrics 2.04 / 0.466 / 1.75).

## Files (new only; no shared-file hooks so far)
- scripts/auto/abstract_multi.py  MultiModel(AbstractModel): all passive bodies, env / body-body / joint-limit candidates,
  per-body balance, scheduled modes off / stick / slide / free.
- scripts/auto/auto_e2e_multi.py   driver (imports auto_e2e: nominal_path, transfer, settings; plan / lp sampler).
- scripts/auto/s4_describe.py, s4_run.sh  helpers. Logs logs/auto/s4/, rows label S4_* in results/auto/bench.jsonl.

## Scene facts (s4_describe.py)
- SpatulaFlipT20H: spatula (free, tool: z +5 cm weighted), toast (free, target). Only contact that can move the toast:
  spatula blade (box) <-> toast crust sphere toast_l (mu 0.3); toast rests on 3 spheres (p1, p2, m) on the table.
- PenBoardT20H: pen (tool, z +5 cm) + 5 pins = SLIDE-joint bodies (not free bodies!), gravcomp 1, damping 1 N s/m, range
  [-12, +2] mm, cost 300 (q + 12 mm)^2 each. Only the pen tip sphere touches the pin heads (condim 1: frictionless).
- BrushSweepT20H: brush (tool, z +5 cm) + 2 crumbs = planar bodies with 2 slide joints (x, y), damping 0.15 N s/m; only the
  bristle block (box) touches them (mu 0.5); the pan wall (environment) stops them. This is why the old scene "found only
  the brush": the cost-weighted crumbs / pins are not free bodies. MultiModel models free AND slide-joint bodies.

## 09:00-10:30 first runs (seed 0, one candidate; label S4_T0..T3)
- T0 pen (INHAND free): NLP 60 s, Solve_Succeeded, plan presses all 5 pins (plan metric 0.0023) but turns the pen 104 deg
  IN THE HAND (base rot 0.006 rad): fingers carry the pen through the per-slot reach boxes. Also found: no stick row on the
  first knot (start contacts) -> pen teleported 5 cm at knot 1; pins drifted 1 mm/knot through the relaxed joint-limit
  complementarity (lambda * gap <= COMP is a large force for 5 g bodies at 2 mm gaps). Fixes: start-contact continuity
  row (env0 / bb0), joint limits as scheduled modes (on where the nominal coordinate is at the bound, else no force).
- T1 pen (INHAND=rigid cores): plan pivots the pen about the PINCH AXIS (the 4 tip contacts are nearly colinear; with
  condim-3 point contacts there is no torsional friction, so this is quasi-statically valid). Transfer: final 1.33-6.7
  (rest 0.466): trace s4_trace2.py shows the middle fingertip reaching the pen at 0.2 s (plan contact 0.8 s) and rolling
  it 3 cm on the table before the grasp -- the approach, not the writing, fails.
- T2 pen (+ rigid in-hand rotation, ROT_TOL = STICK / 5 cm per knot): base now turns 0.45 rad, plan metric 1e-4; transfer
  still knocks the pen (2.97, 0.47).
- T3 pen with transfer sub-knots (S4_UPS=2: IK at interval midpoints, base pose + base-frame cores interpolated): 2.97 ->
  0.90 on the same plan; still above rest.
- Brush (T1, INHAND rigid cores only): NLP at the cap (viol 0.004, accepted), plan metric 0.008 (both crumbs swept to the
  wall) with the brush pivoting in the pinch; transfer knocks the brush away at knot 3 (approach). With rigid in-hand
  rotation (T3) the brush NLP does not converge (balance T 0.15): a nearly colinear pinch cannot hold the torque of the
  sweep about the pinch axis -- the LP-prior grasps are lift grasps.
- Spatula (T1): NLP does not converge (balance T 0.15, bb contact 0.11).

## 09:40-10:20 baseline S4_A (code snapshot logs/auto/s4/code_A; TRY 2, TOP 1, AUTO_INTERLEAVE 1, UPS 2, leads 2/4)
| task | s0 | s1 | s2 | s3 | note |
|---|---|---|---|---|---|
| pen write (rest 0.466) | 0.70 | 0.92 | 0.70 | 0.52 | every plan converges (50-60 s, plan metric ~1e-4: all 5 pins pressed); transfer loses the pen |
| brush sweep (rest 1.75) | - | - | - | - | no accepted plan: balance T at the sweep knots (rigid grasp, colinear pinch) |
| spatula flip (rest 2.04) | 1.83 | - | - | - | s0 one plan accepted; others NLP max-iter / restoration (viol 0.14-13) |
Wall 8-21 min per seed (CPU, 1 core each).

## 10:00-10:40 pen transfer diagnosis (s4_xfer.py re-runs the transfer of a pickled plan; s4_trace / s4_trace2)
- S4_UPS=1 (transfer IK at knots only): the middle fingertip reaches the pen 0.6 s early and rolls it (joint-space
  interpolation cuts below the planned Cartesian approach). UPS=2 removes the early hit: the grasp closes at ~1.0 s.
- After the grasp the pen does not leave the table (T6: base speed 0.1 m/s; T5: 0.3 m/s): the hand rises, the pen stays /
  is dragged; contacts flicker (0-1 mm). SQ_GEO 10 / 15 mm (test only) make it worse (1.07 / 1.14 vs 0.76).
- Plan-side generic additions: break-along-the-normal for environment contacts that open (S4_BREAK=1: tangential
  displacement of the material point <= the opened gap); lead time from the speed limits (first work pose of the tool
  guess: rotation / V_BROT, distance / V_BASE) instead of fixed leads.

## 10:00-10:30 lift-phase isolation (S4_NOTARGET=1: same driver, no work windows = a plain tool lift to z + 5 cm)
- REF = auto_e2e.py (abstract.py) on the same task / seed / candidate (grasp [4,3,4,3]): final 0.217 (pen lifted, pins
  untouched), fpos 1. Its rollout: the thumb arrives first and rolls the pen ~50 deg about its axis into the fingers,
  then the pinch holds and the pen is lifted (s4_trace2 on results/auto/S4_REF_AllegroPenBoardT20H_0.npz).
- MultiModel tool-only plans (NT, NT1 UPS=1, NTf INHAND=free, NTb BREAK=0, NT2 W_TURN): 0.465-0.62 -- the pen never
  leaves the table: fingers settle 0.1-0.2 mm off the barrel, only the thumb in MuJoCo contact, the hand rises without it.
  s4_cmp_ref.py: the two plans have the same contact cores (fingers x = +28 mm, thumb -27 mm, tool frame), forces
  0.04-0.17 N; differences: the reference lifts faster (21 / 28 / 37 mm at knots 4-6 vs 17 / 19 / 21) and its final xy
  returns to the start (its goal weights xyz; mine only the task's weighted rows, z), so the guarded final-position
  correction (|corr| <= 5 cm) applies in REF and is skipped in mine (xy drift pushes |corr| over 5 cm).
  Conclusion: grasp-and-lift of the pen with this equatorial pinch is marginal in transfer (succeeds only after an
  accidental roll in REF); the tool-use plans inherit it. This is the S6 problem (Allegro finger tracking / pinch
  robustness), not the multi-body model.
- Added W_TURN (cost 1.0 per rad^2 of a free body's rotation per knot; removes a 0.13 rad gratuitous roll of the resting
  pen) and removed the tool's own path smoothing (abstract.py has none).

## 10:35 transfer approach along the contact normal (S4_HOVER, default plan.HOVER = 0.02 m, my refine() only)
In the refined transfer grid, the sub-knot before a slot's first contact puts its core HOVER out along the tool's outward
normal at the planned contact (the finger comes over its contact point, then closes along the normal; plan.py's A5 path
uses the same HOVER setting). Same plans, s4_xfer.py:
| plan | no hover | hover 0.01 | hover 0.02 |
|---|---|---|---|
| NT2 (tool-only lift) | 0.465 (pen never lifted) | 0.216 (lifted, = REF) | 0.216 |
| T10 (pen write, lead 3) | 0.546 | - | **0.108** (pen held, carried, pins 0 / 1 / 2 / 4 pressed 4-5 mm of 12) |
First pen-write rollout below the old pipeline's 0.275 and below rest 0.466. Pen sags ~10 mm in the hand and rolls ~1.2 rad
about its own axis at the grasp, so the tip presses short / beside the pins.
- Work-point correction (S4_WC, guarded, my transfer_wc): measure the tool's working geom vs plan at work knots, shift the
  planned motion by the error, re-transfer, keep if better. T10: pass 1 0.108 -> 0.137 (rejected). Kept (cannot make
  worse; costs one transfer).
- S4_C = full gate with HOVER (no WC) launched 10:48 on c14 (pen, brush) and c13 (spatula), TRY 4 TOP 2, interleave 2.
- Polish (GPU g13) of the T10 hover controls (results/auto/S4_T10H_AllegroPenBoardT20H_0.npz) running.

## 10:50 S4_C pen write (automated stages, no polish; HOVER on, WC off): 0/4 solved, finals 0.065 / 0.064 / 0.051 / 0.030
(rest 0.466; old automated pipeline W7A 0.275-0.276; old pipeline + polish 0.056-0.12). Every abstract plan converges
(41-61 s, plan metric 2e-5..1e-4 = all five pins pressed in the plan); wall 8-13 min per seed (1 CPU core).
- Bug found by S4_C: the pivot test indexed Vt[2] with 2-contact grasps (brush / spatula crashed) -> SVD full_matrices; a
  2-point pinch is always a hinge. Brush s0-3 and spatula s0-3 rerun under the same label (S4_WC=0 so S4_C stays one
  configuration). Polish (g13): S4_C pen s1-3 and s0 (label copy S4_C0), plus the T10H test controls.

## 10:50 FIRST PEN-WRITE SOLVE (full pipeline incl. polish), test plan T10 (seed 0)
T10 plan (lead 3, W_TURN) + hover transfer 0.108 -> backbone polish (polish_e2e.sh S4_T10H ... tool, g13, 749 s):
**0.0047 solved** (check_fine: 0.0043 at dt, 0.219 at dt/2 -> not robust). Controls results/auto/pol/plans/P2S4_T10H_AllegroPenBoardT20H_0.npz.
Earlier references on this task: automated 0/4 (0.275), + polish 0/4 (0.056-0.12).
- Brush tool-only diagnostic and 3000-iteration test: the rigid-grasp brush NLP gets WORSE with 3000 iterations (viol 0.31):
  not an iteration cap. Ablation S4_Df (INHAND=free, brush s0-3) launched on c16.

## 11:10 GATE pen write (AllegroPenBoardT20H s0-3), S4_C automated stages + backbone polish (polish_e2e.sh tool, honest)
| seed | automated final (dt / dt2) | + polish final (dt / dt2) | solved | robust |
|---|---|---|---|---|
| 0 | 0.065 / 0.056 | 0.0097 / 0.217 (label S4_C0) | yes | no |
| 1 | 0.064 / 0.064 | 0.0026 / 0.200 | yes | no |
| 2 | 0.051 / 0.079 | 0.0078 / 0.032 | yes | no |
| 3 | 0.030 / 2.74 | 0.033 (miss) | no | no |
**3/4 solved, 0/4 robust** (before: 0/4, automated 0.275, + polish 0.056-0.12). Polish 84-423 s per seed (H100, MEMFRAC 0.3).
The automated controls are themselves fairly dt/2-stable (0.056-0.079 on s0-2); the polished solves are not (polish tunes
to dt; same fragility as the polished cube / screwdriver solves in NOTES_auto). Extra seeds s4-7 (S4_C) running.

## 11:20 slot-tool friction (S4_PAIRMU=1): S4_D = S4_C + pair friction
abstract.py (and my model until now) bounds every robot contact by mu = MIN friction over ALL object geoms, including
geoms the robot cannot touch: brush bristle block 0.25 -> mu 0.19 (handle 1.0), spatula blade 0.3 -> 0.23. MuJoCo's pair
rule is the max of the two geoms. With the pair rule (per slot, over the tool geoms that slot can touch):
brush s3 (plan only): viol 0.227 / 0.049 -> **0.0014 / Solve_Succeeded (56 s)**, plan metric 0.0017 (both crumbs at the
wall in the plan). Spatula s0: still 0.15-0.31 (balance T). Pen: unchanged by construction (every pen geom has friction
1.0; checked with s4_fric.py), so the S4_C pen numbers hold for S4_D.
NOTE for the integrator: the same min-over-all-geoms rule is in abstract.py (AbstractModel.solve / static_grasp) and
lp.build (B['mu']) -- it may contribute to the brush / spatula LIFT failures in the main pipeline (handle grasps planned
at mu 0.19 / 0.23). Not changed (shared files).
- S4_C pen s4-7 (automated): 0.058, 0.069, 0.073, 0.055 (all 8 seeds 0.030-0.073). Polish s4-7 running (label S4_C47).
- S4_D brush + spatula s0-3 launched 11:20 on c14 (8 processes).
- Tested and rejected (default off): work-contact push-through in the transfer (S4_PUSH: the hand + tool shifted PUSH along
  the planned body-body push at work knots, analogue of SQ_GEO): T10 0.108 -> 0.131 (6 mm) / 0.173 (12 mm); S4_C s1 plan
  0.099 -> 0.117 / 0.139. Work-point correction (S4_WC) also rejected on T10 (0.108 -> 0.137, guarded so kept at 0 in S4_C/D).

## 11:40 pen write extra seeds s4-7 (S4_C automated + polish, label S4_C47)
| seed | automated | + polish (dt / dt2, check_fine) | solved | robust |
|---|---|---|---|---|
| 4 | 0.058 | 0.0050 / 0.048 | yes | no |
| 5 | 0.069 | 0.0054 / 0.0085 | yes | **yes** |
| 6 | 0.073 | 0.0033 / 0.017 | yes | no |
| 7 | 0.055 | 0.0106 (miss) / 0.119 | no | no |
**Pen write s0-7: 6/8 solved, 1/8 robust** (full pipeline); automated stages alone 0/8 (0.030-0.073, rest 0.466).
- Brush S4_D s1 trace: plan accepted (2-finger grasp ff + rf, pivot model), but in the rollout the fingertips stop 6-17 mm
  short of the handle and the brush never moves (same as the main pipeline's brush-lift failures: S6 finger tracking).

## 11:45 brush transfer diagnosis (S4_D plans accepted on s0, s1, s3 with plan metric ~0.001; finals at rest)
- s0 (grasp ff + mf above the handle axis, z 5-10 mm on a r 15 mm handle; thumb at the equator): the fingertips reach the
  handle at 0.76 s (1-2 mm), the squeeze ROLLS the handle ~65 deg about its axis (contacts not antipodal; the plan holds it
  by friction), the lift at ~1.5 s leaves it behind. s1 (grasp without the thumb): fingertips stop 6-17 mm short.
- AUTO_DELAY 0.8 (arrival rule) on the s0 / s3 plans: unchanged (1.724, 1.726).
- Test S4_T13: robot-contact friction margin 1.0 (S4_RMARGIN, mu / 2; pushes the NLP toward antipodal pinches) on brush
  s0 / s3 and pen s0 (regression check).
- Shared files changed by the integrator during this run (abstract.py 11:29: RBOUND / EXPAND / STALL; auto_e2e.py 11:17:
  corr_pose / batched transfers): MultiModel + transfer still run on the new versions (s4_describe; T10 transfer 0.109 vs
  0.108). S4_C ran on the 10:48 versions, S4_D on the 11:17 / pre-11:29 versions.

## 11:55 S4_D brush / spatula s0-3 (automated stages; pen = S4_C by construction, see 11:20)
| task | s0 | s1 | s2 | s3 | rest (s0..s3) |
|---|---|---|---|---|---|
| brush sweep | 1.247 | 1.602 | 1.705 (*) | 1.497 | 1.754 / 1.632 / 1.735 / 1.719 |
| spatula flip | no plan | no plan | 2.044 | 2.044 | 2.0445 |
(*) s2's selected row was a NaN rollout (selection bug: 10 + nan never compares; fixed in the driver: non-finite key = inf);
the best finite rollout 1.705 (US_S4_D_..._2_c4_l6_r1) is used for polish; the NaN controls kept as *_nanbest.npz.
Brush: plans accepted on every seed (3-5 per seed, plan metric 2e-4..1.5e-3, both crumbs at the wall); transfer moves the
crumbs on s0 (1.75 -> 1.25) and s3 (1.72 -> 1.50) only. Spatula: 0-1 accepted plans per seed (balance T on the spatula,
body-body forces 5-8 N on a 30 g toast in the failed solves), accepted plans do not flip the toast (plan metric 0.14 / 1.70).
Wall 17-22 min (brush), 33-39 min (spatula) per seed, 1 core.
- T13 (robot-contact friction margin 1.0): brush s3 NLPs Solve_Succeeded in 53-84 s (vs max-iter 130-220 s), transfer 1.52;
  pen s0 0.051 (S4_C 0.065). -> S4_E = S4_D + S4_RMARGIN=1.0 on all three tasks s0-3 (launched 11:58).
- Polish (g13) of S4_D brush s0-3 and spatula s2, s3 running.
- CasADi expansion test (S4_EXPAND=1, my solver call only; abstract.py has the same option ABS_EXPAND): brush s3 lead 4
  1000 iterations 131 s -> 51 s (2.6x per iteration; different iterate path: viol 0.0014 -> 8e-5), lead 6 56 -> 35 s; pen s1
  39 -> 37 s (pen NLPs are build-dominated: ~35 s of the ~40 s is building the Opti problem). Default stays off (results
  change; not rerun on all tasks).

## 12:15 S4_E (= S4_D + robot-contact friction margin 1.0) pen write s0-3, automated: 0.051 / 0.049 / 0.038 / 0.046
(S4_C: 0.065 / 0.064 / 0.051 / 0.030). Polish (label S4_E) running; brush / spatula S4_E running on c14.

## Design summary (what abstract_multi.py / auto_e2e_multi.py do; all from the model + task)
1. Bodies: the tool (passive free body the robot slots touch; abstract.AbstractModel's object) + every other body with
   un-actuated joints and collision geoms: free (pose) or slide joints (coordinates; damping, range, stiffness, gravcomp).
   Targets = non-tool passive bodies with cost weight and goal != start.
2. Candidates (contype / conaffinity / exclude / pair): robot slot-tool (abstract.py), body-environment (sphere / capsule
   centres + radius, else surface samples near the environment), body-body (sphere / capsule side vs analytic sdf of the
   other geom), slide-joint limits. Modes per knot: off / stick / slide / free(relaxed comp.); start contacts carry a
   continuity row; breaking environment contacts leave along the normal.
3. Balance per body (free: force + torque; slide: per-joint generalized force incl. damping, limit force); body-body
   forces equal and opposite; friction by the pair rule (condim 1 -> 0) with the margin.
4. Grasp: a held slot keeps its place in the base frame and the tool keeps its orientation in the hand (no in-hand
   reorientation by weak finger servos), except a colinear pinch (2 points, or cores within 8 mm of a line) which may
   turn about its line (no torsional friction = hinge).
5. Goal: the task's Q rows of the passive bodies at the last knot (normalized); least rotation W_TURN; robot terms as
   abstract.py.
6. Schedules (driver): target nominal paths start -> goal (slide: linear in q, clipped to range; free: slerp + lowest
   resting height); a target moves only in its work window, while its pushing contact with the tool is on (slide);
   targets one pushing geom cannot reach at once are sequenced (nearest-neighbour order from the tool), closer ones
   share a window; windows split [lift + lead, N - 2]; lead from the speed limits (first work pose of the tool guess);
   target environment contacts 'free' from their window on; tool environment schedule = auto_e2e.env_schedules rule.
7. Initial guess: tool rests, then per work knot the tool pose putting the scheduled contacts on their targets, pushing
   along the target motion (least squares), interpolated; base rigid with the tool through the static grasp.
8. Interleaving (AUTO_INTERLEAVE): schedules re-derived from the solved paths, re-solved warm, every round transferred.
9. Transfer: auto_e2e.transfer on a 2x refined knot grid (base pose + base-frame cores interpolated), first contacts
   approached along the contact normal (HOVER = plan.HOVER), final-position correction aimed at the planned tool pose.
10. Polish: polish_e2e.sh (backbone, honest), unchanged.
- S4_E pen + polish (label S4_E_POL rows in bench.jsonl): s0 0.0014 / dt2 0.053, s1 0.0029 / 0.187, s2 0.0061 / 0.051,
  s3 0.045 miss -> 3/4 solved, 0/4 robust (same count as S4_C: 3/4, 0/4).
- S4_D spatula s2, s3 polish: 2.045, 2.044 (at rest; no change).
- S4_D brush polish: s0 1.25 -> 1.02, s1 1.60 -> 1.19, s2 1.70 -> 1.51, s3 1.50 -> 1.65 (polish keeps its own best; all
  misses, rest 1.63-1.75).
- S4_E brush automated: s0 0.848 (rest 1.754; first rollout that moves both crumbs a good way), s1 1.602, s2 1.705, s3 1.522.
  Polish of S4_E brush running; S4_E spatula running.
