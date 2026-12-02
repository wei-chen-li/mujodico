# HANDOFF: contact-location lifting, E0 results and mechanism (2026-11-30, 22:45)

For: the next session on this line, and the user. Assumes you have read `HANDOFF_contact_location_lifting.md` (the plan).
Status: **E0 mostly done (66 rows); E1a partly done; E2-E6 not run.** The solver method (LOC-TUBE) has **not** been built or run.
What was tested is its premise: does a bounded displacement of the contact location, applied to the plans we fail on, buy
cost reduction in the intended contact mode? Run log: `NOTES.md`. Rows: `results/e0_*.jsonl`. Logs: `results/e0_*.log`.

## 0. Bottom line

- **No family passes the E0 gate.** Pass line, fixed in the plan before running: at least half of a family's incumbents with
  `V_best(2h) >= 20%` in the intended mode, with no exploit. Observed passes: cube lift 1/30 rows (an artifact, section 2.1),
  stack 0/14, Allegro bar 0/10, pen 0/4, eraser 0/4, spatula 0/4.
- Under the plan's E0 decision table that means **F6 for cube lift, stack, bar and pen** (location is not the binding constraint
  there) and **"specification / model validity first" for the spatula** (its stored plans are already exploits). The eraser
  fails the criterion but is the one family where large value is locally findable (section 2.5). One more look is warranted there.
- **The mechanism is fairly clear and is the same across families** (section 3):
  1. **The value of a contact location is gated by motion.** With the controls frozen, the intended mode is often *reachable*
     (cube: opposed pairs within 2h in 4 of 12 hand-offs) but *worth almost nothing* (4-9%), because a grasp pays only through
     squeeze, friction and an upward motion together, and the failed plans do not contain that motion.
  2. **Where value exists, it is unilateral.** Every large gain comes from a single displaced normal force: pressing the cube
     down, pushing a bar or eraser up from below, or the stack push. A single force changes the object's motion at first order.
     An opposed pair cancels at first order and pays only jointly with squeeze and lift. A local relaxation of location
     therefore prefers pushes and supports, the same failure as the push basin and the free virtual forces.
  3. **At coarse smoothing, the location mostly re-aims the smoothing artifact.** At x10 the do-nothing cube cost is 95 vs
     57 at x1 (the smoothed model already moves the cube), and the best displacement presses down on the top face to cancel it.
     First explorations run at coarse smoothing, which is exactly where LOC-TUBE was meant to act.
- **What this does not show** (section 4): E0 freezes the controls, so it cannot see location and motion being optimized
  together, which is what an IP with LOC-TUBE would do. Point 1 says that joint effect is the whole question. Point 2 says a
  local method that sees the joint problem would still be pulled toward the unilateral modes first. Section 5 has one cheap
  test that settles this directly before anyone builds the solver plumbing.

## 1. What was run

**Patch** (`scripts/loc_patch.py`). Wraps `mjx._src.collision_driver.collision`. While an offset context is active, the world
positions of the lifted geoms are shifted by `delta` before the colliders run and restored afterwards. Gap, normal and point
come from one collider evaluation. The contact Jacobian uses the shifted point and the geom's own body, so the force is
two-sided (D2). `delta` enters as a traced array through a trace-time context; no `nuserdata`. Modes and scope used in E0:

- **Shift mode** (the real pad itself is shifted), not real + ghost (D1 default). Simplest for a probe.
  Consequence: the real pad no longer touches where it really is, and the shifted pad can pass through the object or the table.
- **World frame** (D3 not exercised).
- Scope: robot geom vs free-body geom (`lifted_pairs`). Spatula: also `TOOLG=sp_blade` (blade vs toast, D6).
- Gripper: 4 pad spheres. Allegro: 6 robot geoms (unnamed; fingertips + palm).

**E1a checks** (`scripts/loc_check.py`, GripperCubeLiftGrasped s0, f64 CPU):

| check | result |
|---|---|
| 1. delta = 0 bit-identical | values bit-identical (stage_equality, dynamics, true_step); Jacobians equal to <= 2e-14 relative (XLA re-association, not bit-exact) |
| 3. forward mode vs FD in delta | contact law rel 2.2e-5. true_step rel 3.4e-2 at every h, but true_step's d/du **without** the patch has the same 2.6e-2 gap: a property of the existing derivative |
| 5. patch loaded, no context | the original function path; holds by construction (not run on a gate seed) |
| 2, 4, 6 | not run (need the ghost model / transcription extension) |

**Probe** (`scripts/loc_probe.py`). Per incumbent: frozen controls `U`; `delta` constant per lifted geom over thirds of the
horizon; rollout = `true_step` (full constraint law incl. joint limits) at smoothing `cs x MULT`, `far_field_margin 0.01`
(LMS_KW), MULT in {10, 1}; cost = state cost (Q, Qf; control cost is constant). For `eps` in {0.5, 1, 2, 4} h and 'unb'
(0.25 m), h = smallest half-size of the lifted objects:

- `V_local`: L-BFGS from delta = 0 on a smooth radial squash onto `|delta_kb| <= eps`.
- `V_best`: also 8-12 random starts (batched Adam), the best polished by L-BFGS.
- Mode at the best 2h / unb delta: `opp` = min n_i.n_j over simultaneously loaded robot-object contacts of different robot
  bodies (force > 5% of the object weight); `up` = max upward component of the force direction on the object; loaded faces in
  the object frame; peak object speed and spin vs VG_V 3 m/s, VG_W 25 rad/s.
- Gripper on CPU (NSTART 12, ADAM_IT 40, LBFGS_IT 30). Allegro on GPU with planning model `<task>Heavy100`; bar at the same
  settings, H = 240-300 tasks reduced (NSTART 8, ADAM_IT 25, LBFGS_IT 20).

**Incumbents.** Cube lift: zero controls s40/47/56; S2 first-exploration hand-offs (`pb` record of `cx/FS2_<s>.pkl`)
s40-45, 47, 48; S2 final failed plans s40, 47, 56, 61. Stack (GripperCubeStackSymH): zero s2/3; SHK0 push plans s2-6.
Allegro bar (AllegroBarLiftH): zero s0; ABRFS misses s1, 4, 10 (12, 13 did not fit in the GPU allocation). Pen
(AllegroPenBoardT20H): PEN20N s0 (0.46 cluster), s12 (0.22 cluster). Eraser (AllegroEraserWipeT20H): ERT20N s0, s1.
Spatula (AllegroSpatulaFlipSST20H): SSK5 s0, s1. S2 hand-offs were not pre-classed ONE / SAME (no stored labels for FS2);
the d = 0 mode columns below stand in.

**Known defects.** (a) In these rows L-BFGS sometimes returned its last point, worse than the start (negative `V_local`,
e.g. stack s2 x10 4h -3.44). Fixed after the runs started (now keeps the best iterate seen); affects `V_local` only.
(b) Spatula h = 4 mm comes from the handle radius, not the toast, so its eps grid is 2-16 mm instead of toast-scale.
(c) The mode test requires the two opposed contacts to be loaded at the same step.

## 2. Results

Format: `V_local / V_best` at 2h; mode at the best 2h delta. Full table: `python3 scripts/loc_e0_table.py results/e0_gripper.jsonl`
(and `e0_allegro_v2.jsonl`, `MODE_REQ=up ... e0_spatula_v2.jsonl`).

### 2.1 Cube lift (do-nothing cost: 56.7 at x1, ~95 at x10)

| incumbent | x1: V(2h) | x1 mode at 2h | x10: V(2h) | x10 mode at 2h |
|---|---|---|---|---|
| zero s40/47/56 | 0 / 0 | no load | 0.16-0.20 | **no loaded contact** (far field) |
| S2 hand-offs (8) | 0.01-0.07 / 0.01-0.09 | **opposed pair in 4/8** (s41 -1.0, s43 -0.98, s47 -1.0, s42 -0.47); up to 1.0 under the cube in s42/45/47/48 | 0.47-0.66 / 0.56-0.81 | top-face load, force **down** (up -0.3 to -1.0) |
| S2 finals s40/61 | 0.03-0.11 | no opposed pair | 0.58-0.60 | top face, force down (-0.98, -1.0) |
| S2 final s47 | **0.66 PASS** | opposed (-0.91) | 0.54 / 0.62 | top face, down |
| S2 final s56 | 0.39 / 0.42 | no opposed pair | 0.58 | top face, down |

- At x1 the hand-offs **barely touch the cube** at delta = 0 (0-1 loaded steps in 6/8; the cube is unmoved: J0 55-58 = do-nothing).
- Best x1 cost over all hand-offs: 49-55, i.e. at most ~13% below do-nothing; the goal (8 cm lift) is cost ~0.
- The single PASS (final s47) and the 0.39 of final s56: those plans score **worse than doing nothing** under the x1 model
  (161, 92.5); the displacement brings them back to 54-55, the do-nothing level. Not a lift.
- Unbounded: best mode is often a pad **under** the cube pushing up (-z face, up = 1.0) and still removes <= 6% at x1.

### 2.2 Stack (SymH; SHK0 push plans)

V(2h) 0.43-0.80 / 0.74-0.94 at both x1 and x10, reached already at 0.5-1h; zero controls: 0 at x1. Mode: top / side loads,
no opposed pair, object speed 0.9-1.7 m/s (spin up to 35 rad/s, flagged as exploit in 2 x10 rows). Reading: a 1-2 cm shift
restores the push / flick that the stored plans make under the true law but miss under the smoothed one (pushing removes
~93% of the stack cost: `stack-allegro` diagnosis). **Not verified on a rollout video.** As the plan predicted for E6.

### 2.3 Allegro bar (ABRFS misses)

- s0 (zero), s1 (the 0.638 do-nothing plan): 0 at every eps **including unbounded** (25 cm), both smoothing levels.
  The hand never comes within reach of the bar.
- s4: x10 0.01 / 0.19, x1 0.03 / 0.18, a **plateau** (only random starts find it). Mode: force on the bar **up from below**
  (up 1.0, faces +z / -y), opposition -0.33 at best.
- s10: x10 0.16 / 0.16, x1 0.17 / 0.17, same mode (up 1.0, +z / -y or -y, no opposition).
- s12 (added 23:20): x10 0.00 / 0.12, x1 0.00 / 0.11, a plateau; force up from below (up 1.0, -x / -y), opposition -0.08.
- s13: x10 0 at 0.5-2h; x1 not reached before the GPU allocation ended.

### 2.4 Pen

s0 (0.46 cluster): x10 0.11, no loaded contact; x1 **0 at every eps, unbounded included**, no load. s12 (0.22 cluster):
x10 0.17 flat from 0.5h to unb (a small fixed gain, no eps dependence), up 0.47, no opposition; x1 ~0.03 at 0.5-2h (partial).

### 2.5 Eraser (the one open case)

| | x10 V(2h) | x1 V(2h) | mode at 2h |
|---|---|---|---|
| s0 | 0.16 / 0.36 (plateau) | 0.21 / 0.35 | force on the handle up (1.0), faces -y/-z or +x/-x/-y, **no simultaneous opposed pair** |
| s1 | **0.46 / 0.46** | **0.39 / 0.44** | up 0.97-0.99, faces +-x and +-z loaded at different steps, eraser at 0.15-0.40 m/s |

Large and locally findable at both smoothing levels. It fails the opposition test, but the test needs opposed loads at the
same step; contacts on +x and -x at alternating steps under an upward force could be a sloppy hold or a juggling push.
**Look at the 2h-displaced rollout before deciding** (section 5, item 3).

### 2.6 Spatula (blade vs toast + hand vs handle)

- At x10 the stored plans are **already exploits at delta = 0**: toast spin 30 rad/s, |dJ/d delta| ~ 1e16. The 45-76% "gains"
  come from random starts (local 0.01-0.61 with |delta| ~ 0) and amount to damping a chaotic rollout.
- At x1: s0 0.04 at 2h, 0.21 only unbounded; up 0.58 at 2h (some upward force on the toast); s1 0.04 at 2h, 0.31 unbounded.
- Zero controls, x10 (partial, stopped): local 0.12 vs random-start 0.85 at 2h, the same chaotic pattern.

Pen zero controls (added): x10 0.05, no loaded contact.

## 3. Mechanism

### M1. Location value is gated by motion

Evidence: cube x1 hand-offs reach opposed pairs within 2h (4/8) and still gain only 4-9%; an underside pad (-z, up 1.0) gains
<= 6%; the bar plans that never approach gain 0 even with 25 cm of reach; pen s0 gains 0 with no load at any reach.

Reading: a grasp lift needs three things at once: contacts on opposed faces, a squeeze (normal force) and an upward motion
of the contacts so friction carries the object. The failed incumbents lack the motion. They hover, or move the wrist without
lifting while near the cube. That is the known cube residual ("conversion": hover-and-yank, collapse-restoration handoff), and
the Allegro "wrist trap / no approach" classes. Moving the contact point does not create the motion, so in a failed plan the
intended mode is worth ~nothing.

Consequence for LOC-TUBE: the plan already listed "the pads follow the virtual contacts" (H3) as the likeliest failure. M1 says
the other direction matters as much: the virtual contacts only have value **if the pads already move as a grasp needs**.
While `delta` is interior, the optimum over `delta` does not depend on where the pad is (plan section 2.1), so a saturated
`delta` is the only thing that pulls the pad toward the grasp. It pulls toward the location, not toward the squeeze-and-lift motion.

### M2. Unilateral forces dominate any local location relaxation

Evidence: every large gain is a single unilateral force: the cube pressed down (x10, 7 of 12 plans, up -0.5 to -1.0); the bar
pushed up from below (s4, s10, up 1.0); the eraser held up from below (up ~1, no simultaneous opposition); the stack push.
Opposition appears with value only once (cube final s47, M1's artifact).

Reading, first order: moving one normal force changes the object's acceleration and hence the cost at first order. An opposed
pair applies equal and opposite normal forces. Its net wrench is zero, so its first-order effect on the object is zero unless
the friction it enables is used at the same time. Hence `dJ/d delta` points toward unilateral modes first, at every smoothing
level. This is the same structure as the push basin (stack) and the far-field repulsion (bench 5.7). The plan's argument that a
displaced contact "is always realizable by some pad placement, apart from reachability" (plan section 1.1) is right, but for the
modes found here reachability *is* the problem: under the cube or the bar is behind the table, and the gripper pads are not even
modelled against the table. So the relaxation makes a non-grasp lift (support from below) cheap, which is the free-virtual-force
failure (`vfilqr.py`) in a milder form.

### M3. At coarse smoothing the location re-aims the smoothing artifact

Evidence: zero-control cube rows gain 16-20% at x10 with **no loaded robot contact** (the far-field tail at ~15 cm), growing
roughly linearly in eps; the x10 do-nothing cost is 95 vs 57 at x1 and the x10 hand-off costs 164-185, because the smoothed model
already moves the cube; the best displacement then presses down on the top face to pin it. First explorations start at coarse
smoothing, so this is where LOC-TUBE would mostly act. There it would mostly steer the artifact rather than the contact.

### M4. Model validity first where the model is already broken (spatula)

The spatula plans are exploits in the planning model at delta = 0 (spin, |g| ~ 1e16); a location relaxation on top of that
measures chaos, not reach. This agrees with the `handoff_2026-11-30b_allegro` finding (VG_W, step-doubling).

### Not a mechanism: plateaus

H1b fails in places (bar s4, eraser s0 at x10, spatula, stack s2 / s6 at x10: `V_local < 0.5 V_best`) but not systematically.
Where value exists in the cube and eraser rows, the local solve mostly finds it. Plateaus are not the main story.

## 4. What we can and cannot conclude

Can conclude, at the plan's own gate:
- A bounded location offset (<= 2h) applied to the plans we currently fail on yields no intended-mode value in any family.
  E2-E6 as planned should not run on the current evidence (cube, stack, bar, pen: F6; spatula: model validity first).
- The hard-equality version (LOC-EQ, the question as first posed) was not run. The plan's argument (no new search direction)
  stands, and M1/M2 give no reason to expect more from it.

Cannot conclude:
- **Joint optimization.** E0 freezes the controls. An IP with LOC-TUBE optimizes location and motion together, and M1 says
  exactly that coupling is what matters. M2 predicts the joint problem is still drawn to unilateral modes first, but that is
  reasoning, not a measurement.
- **Ghost vs shift.** In shift mode the real pad's own contact is removed while displaced. A ghost keeps it; that could only
  add non-penetration resistance, not grasp value, so it is unlikely to change M1/M2.
- **Sample size.** Cube 15 incumbents x 2 smoothing levels; Allegro 1-4 per family; spatula with a too-small eps unit.

## 5. Suggested next steps (none run)

1. **E0-J, the one test that settles "location adds value beyond motion"** (cheap, no solver change, reuses `loc_probe.py`):
   on the same incumbents, optimize `(U, delta)` jointly vs `U` alone (same optimizer, same budget, same eps), at x1 and x10.
   LOC-TUBE is worth building only if the joint optimum is in the intended mode and clearly better than `U` alone. If `U` alone
   gets there, the bottleneck is the solver's search, not the model. If both find pushes, M2 is confirmed for the joint problem.
2. **If the line continues: remove the unilateral escape, not add more freedom.** Two options, both consistent with no cost
   shaping: (a) the displaced contact keeps the true geometry between pad and target point (ghost collides with the table and
   object, D8-like), so under-support is not free; (b) restrict `delta` to the object's tangent plane at the current witness
   point (slide along the surface, not through the object or table). Each needs one E0 rerun before any solver work.
3. **Eraser:** render the 2h-displaced x1 rollout of s1 (and s0). If it is a hold-and-wipe, the eraser is the one family that
   passes on substance, and E0-J should start there.
4. Rerun the rows with negative `V_local` using the fixed optimizer (affects `V_local` only); finish bar s12/s13 and pen /
   spatula zero-control rows (low priority).
5. Otherwise return to the F6 list in the plan (conversion via closed-loop read-outs, terminal-equilibrium condition,
   dead-end residual-wrench test, eraser / pen stall diagnosis).

## 6. Files

| file | what |
|---|---|
| `scripts/loc_patch.py` | collision offset patch (shift / ghost-ready, world / object frame, `lifted_pairs`, `tool_regex`) |
| `scripts/loc_check.py` | E1a checks 1 and 3 (+ 3b, the no-patch d/du comparison) |
| `scripts/loc_probe.py` | E0 probe (env: MULTS, NSTART, ADAM_IT, LBFGS_IT, UNB, CAND, TOOLG, PLAN) |
| `scripts/loc_e0_table.py` | table + per-family decision (MODE_REQ=opp / up) |
| `results/e0_gripper.jsonl` | cube + stack, 44 rows (CPU) |
| `results/e0_allegro_v2.jsonl`, `results/e0_spatula_v2.jsonl` | Allegro rows (GPU, jobs 7437415 / 7435439) |
| `results/e0_smoke.jsonl`, `results/e0_allegro_cpu.*` | smoke tests (ignore) |

Reproduce a row: `source pace_env.sh; JAX_PLATFORMS=cpu IPPAS_EXPORT='' MULTS=10,1 NSTART=12 ADAM_IT=40 LBFGS_IT=30
.venv/bin/python mujodico/docs/handoff_2026-11-30_lift/scripts/loc_probe.py OUT.jsonl GripperCubeLift:47:<cx>/plans/FS2_GripperCubeLift_47.npz`
(Allegro: on GPU, `PLAN=Heavy100`; spatula: `TOOLG=sp_blade`).
