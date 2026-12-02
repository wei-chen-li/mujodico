# Automatic geometry: contact planning built from the MuJoCo model and the task (2026-12-01)

## 1. Why

The geometry-scaling run (NOTES_geo.md) reached 20/20 robust on the Allegro bar, screwdriver, pen, brush and spatula lifts
and 36/40 robust on the gripper cube lift. Much of what makes it work is written by hand for each task family:

| stage | hand-written now |
|---|---|
| abstract model (`pinch_allegro`, `grip3d`, `gen_pinch`) | grasp type (finger group vs thumb, two jaws), planning plane, inflated-square handle, side-contact band, reach boxes, support law per tool (roll / slide), grasp point on long tools, jaw / pair exclusions |
| transfer (`xfer_tool.py`, `xfer_grip.py`, `kseed.py`) | pinch plane perpendicular to the handle, three finger pads spread 4 cm along it, palm-down wrist, wrist yaw = tool yaw, approach speed 0.3 m/s, pad names |
| task wrappers | stack: dome obstacle over B, goal yaw applied in proportion to carry progress |

Goal: build all of it from the MuJoCo model and the task (start state, goal state, cost), with nothing specific to a robot,
an object or a task family. Remaining inputs: the task, generic rules (section 3), and solver settings (friction margin,
horizon, patch density, sampler sizes), each fixed once for all tasks.

## 2. What the new pipeline is

The abstract model is the set of collision geometries. The wrench LP assigns robot collision geoms (slots) to object surface
patches at each time step, subject to force and torque balance of the object along a nominal path, friction cones, support
contacts with the environment, and kinematic reachability sampled from the robot. Sampled assignments are checked exactly by
whole-robot inverse kinematics in MuJoCo; the transfer is the same IK plus force feed-forward through the actuator gains.

## 3. Steps

**A1. Scene extraction** (`scripts/auto/scene.py`). From the model and the task only:
- objects = free bodies whose pose rows carry cost weight (`Q`); moving objects = goal pose different from start; objects
  with goal = start (stack's cube B) are kept as objects that must stay put.
- robot = bodies moved by actuated joints (actuator transmission -> joint -> body subtree); environment = everything else.
- slots = robot collision geoms that can collide with an object geom (contype / conaffinity bits, `<exclude>`, `<pair>`).
- object patches = surface samples of every object collision geom at spacing h (point, outward normal, tangent basis, area,
  geom id) in the object frame: sphere, capsule, cylinder, box, ellipsoid, mesh (faces).
- support contacts = object geoms that can collide with environment geoms, with the pair friction (MuJoCo's max rule) and
  the contact points at the start pose (lowest points / sampled surface within 2 mm of the environment surface).
- actuators: type (position / velocity / motor), gain, control range; joint limits.

**A2. Kinematic sampling** (`scripts/auto/kin.py`). Random robot configurations within joint limits (base / wrist joints
included):
- per slot: contact point and outward direction of the slot surface;
- per slot pair: range of distances between their surfaces and of the angle between their outward directions (necessary
  condition for two simultaneous contacts; independent of the floating base);
- reach time from the start configuration to each slot pose at the joint speed bound (actuator control range / gain).

**A3. Object path** (`scripts/auto/path.py`). Straight interpolation in position and orientation from the start pose to the
goal pose. If the swept object collides with the environment or another object, replace it by an object-only collision-free
path (sampling planner over the object's pose). Objects with goal = start keep their pose.

**A4. 3D conditional-balance LP** (`scripts/auto/lp.py`): the SA-1 LP of `wrench_lp.py` in 3D over (step, slot, patch):
force + torque balance about the object's centre of mass at each step (object path from A3, gravity, required wrench from
the path's acceleration), pyramidal friction, support contacts from A1, reach pruning and pairwise exclusions from A2. Prior =
LP activity + 20% reach-admissible mix.

**A5. Rounding by exact kinematics**: sample per-slot contact sequences from the prior (per-slot FFBS, as in
`fingers_planb.py`); score by the mode-fixed LP; check the best candidates by whole-robot IK at every step (assigned slots
on their patches, free slots at least `clear` from every object, joint limits, per-step joint motion within the speed bound).

**A6. Generic transfer**: IK trajectory from A5 (regularized toward the start pose and away from joint limits) + force
feed-forward J^T f / gain per actuator type + the arrival rule (hold the object's planned motion until every planned contact
is made) + tracking ILC + robust plan selection. Report simulator rollouts per seed, and an open-loop ablation (no ILC, no
arrival rule, no selection).

## 4. Hypotheses and pass / fail

| id | claim | test | pass |
|---|---|---|---|
| HA1 | A1 recovers the hand-written scene facts | print slots, supports, patches for the 6 task families | gripper: 2 pad slots (4 spheres), table supports; Allegro: 4 tip slots (+ links), tool supports with correct friction; pen supports on its axis |
| HA2 | A2 recovers the hand-written grasp structure | top pairwise-compatible opposing slot pairs | gripper: left vs right pad; Allegro: thumb vs ff / mf / rf |
| HA3 | the 3D LP alone finds grasps | prior on CubeLift, bar, pen | opposing slots on opposite sides, force balance with slack 0 on lifting steps |
| HA4 | end to end matches the hand-written pipeline | CubeLift s40-79, AllegroBBarLift20H / Screwdriver / Pen / Brush / Spatula Lift20 s0-19, honest judge, dt/2 robustness | within 3 seeds (lifts: 20 seeds) / 5 seeds (CubeLift) of the hand-written results |
| HA5 | open-loop share | same, no ILC / arrival / selection | reported, no threshold |
| HA6 | stack works with the automatic path | GripperCubeStack s0-19 | solves >= hand-written (P0 6/20) |

Failure modes to watch: LP size (Allegro: ~20 slots x a few hundred patches x 15 steps; prune by reach first); many sampled
sequences failing IK (pairwise compatibility is only necessary; raise K, or add triple compatibility from A2 samples);
unintended grasps (palm, knuckles, pushing) — inspect GIFs before counting.

## 5. Order and stopping

A1 -> HA1, A2 -> HA2 before any LP work. A3-A4 on CubeLift and the bar first (HA3), then A5-A6 (HA4) on CubeLift, bar,
screwdriver, then the three tools, then the stack. Stop and report if HA2 or HA3 fails on the gripper.

## 6. Results so far (2026-12-01 evening)

**A1 / HA1 pass** (`scripts/auto/scene.py`, 7 tasks, nothing named): gripper slots = the 4 pad spheres on the two jaws;
Allegro slots = the 4 fingertip capsules (+ the 2 palm capsules on the bar, whose collision bits allow palm contact; the
hand-written model ignores it); supports = the cube's bottom face, the bar's four 4 mm spheres (exact, via
mj_geomDistance), two axis spheres for pen and screwdriver (rolling will come from the torque balance), knob + flat blade
(mu 0.6) for the spatula, three spheres for the brush; finger servo gain 1 for pen / brush, 3 otherwise. Supports = samples
within 0.5 mm of the object's smallest gap (starts may hover 1 mm); all object-environment collision pairs are kept for
per-step resolution along the path (the stack's A-on-B support only exists at the goal).

**A2 / HA2: gripper pass, Allegro different from the hand-written structure** (`scripts/auto/kin.py`, 6000 random joint
samples). Pairwise core-distance ranges + squeeze capacity (largest lam with |lam (J_i - J_j)^T u| within the actuator
torque bounds; floating base cancels) at the object's antipodal width, patches whose slot core would sit inside the table
removed:
- gripper: cross-jaw pad pairs 40-43 N, same-jaw pairs 0 (fixed 20 mm apart): the jaw structure is recovered.
- Allegro bar / pen: thumb-finger pairs 45-62 N, but finger-finger pairs (ff-mf 121 N, mf-rf 94 N: one finger flexed, the
  other extended, a scissor pinch) and palm-finger pairs (47-55 N) are just as feasible. The finger servos are symmetric
  position servos, so a finger pushes outward as hard as inward. "Thumb opposes the finger group" is a restriction the
  hand-written model imposed, not something the model forces. Capacities are upper bounds (gain x full control span).
- Consequence for A4-A6: the LP and the exact IK must choose among all these grasps; table blocking and whole-hand IK
  (fingers must not cross each other or the table) are the remaining discriminators. Whether scissor or palm grasps count
  as acceptable solutions is the user's decision (they are legal in the model).

**A4 LP speed (2026-12-01 night).** The SA-1 LP is a staircase: large per-step blocks (all conditional "world" copies of
the forces and balance rows) linked across time only by the switching penalty gamma |a_k+1 - a_k| on the slot-region
activities. Monolithic HiGHS on CubeLift (4 slots, 15 steps): 6 regions > 10 min (killed). Per-step stage LPs in parallel
(`lp.solve_decomposed`, temporal consistency left to the Markov sampler): **6 regions 2.3 s, 12 regions 23 s** (200k vars).
Pair exclusions must use the regions' member patches (exact core-distance interval); widening by region extent let one
jaw's two pads (rigidly 20 mm apart) sit on opposite cube faces. 12 regions: 136 exclusions, slack 0 on every step.
Next scale-up options: ADMM on the activities to restore temporal coupling if the per-step priors are too jumpy; batched
first-order LP (PDHG / PDLP-style) in JAX across steps and seeds on the GPU, since every stage block has the same structure.
- Batched PDHG (scripts/auto/gpu_lp.py, JAX, H100): all 15 stage LPs of a seed share one matrix, cost and rhs (verified),
  only bounds differ -> one sparse matrix x 15 iterates. Ruiz + Pock-Chambolle scaling, PDLP restarts (sufficient 0.2,
  necessary 0.8 without progress, artificial 0.36). CubeLift K6: 20k iterations in 21-40 s; primal / dual residuals 1e-5,
  duality gap stalls ~1e-2 (degenerate: slack penalty 100 next to unit activity costs); 14/15 stages to 1e-4 in the last run.
  Against HiGHS per stage: same slack per stage, activities within 0.03 (0.42 on the lift step), objectives within 12%
  (PDHG slightly infeasible). **Not faster yet**: HiGHS 17.6 s serial / 2.3 s with 15 processes vs PDHG 21-40 s. GPU only
  pays off at the Allegro size (bar 6 slots x 12 regions: HiGHS stage LPs take minutes) or batched across seeds; needs a
  better restart / step rule (and fp32 -> fp64 for the gap) first.

**A4 LP results.** Pen (4 tip slots, 12 regions): balance at every step after raising the per-contact force bound from mg/mu
(carried over from the gripper) to 4 mg/mu (a round object gripped on its upper half needs more normal force); 118-200 s
per seed on a shared CPU node. Bar (6 slots incl. palm, 12 regions): 366k vars, slack ~0, but 2420 s per seed (shared node)
-> the GPU solver is needed at this size.

**A5 + A6 end to end on the pen (scripts/auto/plan.py), AllegroPenBoardLift20 s0-7, honest law: 0/8 solved so far.**
Fixes found by tracing (all generic): object motion starts SETTLE = 2 knots after the sequence's last first contact
(the LP's earliest-arrival estimate is too early); approach knot hovering 2 cm out along the contact normal; full-grasp
IK pose first, approach knots regularized toward it; ranking slack + 0.02 x lift knot; IK feasibility made strict (table
and clearance penalties >> target weight; reject target miss > 3 mm or penetration > 1 mm) — before, the IK reported 0.1
mm error while two fingertips sat inside the table and never reached the pen in simulation.
| arm | solved | best finals |
|---|---|---|
| AUTO2 (before the strict check) | 0/8 | 0.26, 0.27, 0.64.. |
| AUTO5 force-aligned (equator) contacts | 0/8 | 0.67.. (4 ejections) |
| AUTO6 region-centre contacts | 0/8 | 0.22, 0.26, 0.27, 0.27 |
| AUTO7 = AUTO6 + delayed lift compressed into the remaining time | 0/8 | 0.27, 0.34, 0.44, 0.46 |
| synchronized arrival (advance late chains), s0 | 0/1 | ejection, NaN |
Best trace (AUTO6 s0): the pen rises 1.6 -> 6.2 cm and is still rising at 3 s, held by two fingertips; the middle finger
and thumb never arrive (the fast first approach nudged the pen 4 cm at 0.2 s), so the arrival rule spent its full 0.8 s.
Open: (1) approach speed (one 0.2 s knot from start to hover; bound per-knot joint motion by the servo dynamics);
(2) final-position ILC (the hand-written transfer's main closer; not yet in the generic transfer); (3) prefer sequences
whose opposing slots close together.
- Three generic fixes (servo-paced knot times from kp / kv with lag bounds 0.05 rad / 5 mm; final-position ILC by re-solving
  IK on a corrected object path; closing-spread ranking): pen AUTO8 (paced) / AUTO9 (not) 0/8, finals 0.64-0.72, worse
  than AUTO6. Paced plans do not fit the 3 s horizon (wrist 5 cm/s, fingers 0.17 rad/s).
- Cube (GripperCubeLift s40-47), first automated end-to-end runs: per-slot Markov sampler 0/8, every plan untouched
  (0.6385): sequences with pads mostly free and scattered single contacts; the IK snaps back to the start pose on all-free
  knots and flips the wrist ~90 deg for lone contacts.
- **Whole-grasp sampler** (`sample_grasps`, default): one region per slot at the held step from the prior, incompatible
  regions excluded as slots are placed, all contact slots close together at the slowest arrival and hold to the end.
  **Pen s0-7: 1/8 solved (s0, final 0.0045; dt/2 1.08, not robust)** — the first end-to-end automated solve; near misses
  0.13 / 0.20 / 0.22. Cube s40-47: 0/8 (finals 0.71-13.5: cube knocked; most sampled grasps fail the IK check).
- Gap to the hand-written pipeline, ranked: (1) no nonlinear mode-fixed refinement of contact points / forces / wrist path
  (the abstract IPOPT solve's role); (2) diffuse prior: a jaw's two pad spheres are independent slots (merge slots on one
  rigid body, detectable as zero distance variance in the kinematic samples); (3) crude approach (single hover knot).
- GIF: results/geo/gifs/auto_pen_s0.gif, on the page (version 4).
- Mode-fixed refinement (scripts/auto/refine.py; per knot SLSQP over joints + per-contact 3D forces; contact point / normal
  from mj_geomDistance; depth, side, clearance, table, friction margin 30%, fn >= 0.1 mg, force + torque balance about the
  CoM on held knots). Bug 1: penetrating pairs come reversed from mj_geomDistance; the sign flip was a no-op -> every
  candidate rejected. Fixed: the refinement now separates holdable grasps (violation ~0) from one-sided / too-few-contact
  ones (violation ~10).
- **Bug 2 (all automated runs before this point): the force feed-forward was zero.** plan.controls called mj_jac after
  mj_kinematics only (no mj_comPos) -> zero Jacobians -> no planned squeeze ever applied. Fixed.
- After both fixes (whole-grasp sampler, top 2): pen no refinement 0/8 (best 0.11, 0.39), pen + refinement 0/8 (0.66+,
  ejections), cube 0/8 both ways (cube knocked; with refinement only 2 seeds keep a candidate). The earlier pen s0 solve
  does not reproduce.
- Refinement trace (pen s6): sensible two-contact pinch (ff vs thumb, 0.62 N each) but it moves the wrist up to 0.28 rad
  from the IK pose on approach knots -> wrist lag -> early knock.
- Backbone polish from the PENG / CUBE2 controls: running (H100 7471250).
- **Walkthrough, GripperCubeLift s40** (scripts/auto/walkthrough.py; plots in results/auto/walk/GripperCubeLift_40/, on the
  page v5): scene fine (12 regions on 5 faces, bottom blocked); prior weak (pads ~80% free after the lift step, activity
  0.03-0.1 smeared; suspect the per-contact bound raised to 4 mg/mu); 27/32 grasps fail IK (5-47 mm; split-jaw
  assignments), 2/5 accepted by the refinement (best: one pad on the top face, one on a side, 2-2.6 N); rollout: pads sweep
  through the cube at 0.1-0.25 s (knocked 3 / 6 cm) because approach knots are regularized toward the final grasp pose
  (jump to the grasp at knot 1). LP via lp_ipm took 542 s here (GPU shared with the polish job + first compile; the other
  thread reports 1.3-2 s per seed on an idle GPU).
- Next (generic): approach knots from a pre-grasp hover pose with the object as obstacle; LP force bound from the squeeze
  capacity (A2) instead of a weight multiple; merge slots on one rigid body (zero distance variance in the A2 samples).
- Rigid-body orientation check: not useful for sphere slots (a sphere contacts with whatever point faces the contact; two
  spheres on one body are coupled only by distance, which the pairwise test already uses exactly). Relevant for capsule /
  box slots (Allegro fingertips, links); not implemented yet.
- Conditional (SA-1 world) sampler (`lp.joint_at_stage` = held-stage LP on CPU returning Y[i,j,i2,j2], 17 s cube;
  `sample_grasps(joint=...)`, default AUTO_JOINT=1): cube s40, 32 grasps: marginal 5 IK-feasible / 1 refinement-accepted,
  conditional 2 / 1. No gain: the LP only knows pairwise distance exclusions, so its conditionals cannot encode the
  multi-slot coupling the IK rejects (parallel jaws opening along one axis). Fix belongs in the kinematic model the
  sampler / LP sees (or in the trajectory optimization), not in the conditioning.
- Backbone polish (honest, fpjmr / tool_fast from the PENG / CUBE2 controls, which predate the feed-forward fix): pen 0/8 but close (s7 0.021, s0 0.051, s4 0.079, s5 0.156, s2 0.164); cube 0/8, untouched (0.61-0.64): no grasp in the start controls to refine.

### Decision 2026-12-02: mode-fixed backbone instead of a separate trajectory optimizer
- scripts/auto/traj_opt.py (CasADi / IPOPT, quasi-static, block finite-difference Jacobians in Python) was too slow: no
  result on the first cube candidate within 18 min (~480 FD constraint evaluations per Jacobian, L-BFGS). Stopped.
- It duplicates the backbone (IP-PAS / LMS: full MuJoCo contact dynamics, lifted contact forces, MJX gradients, GPU). The
  backbone's weakness is contact discovery, which the LP prior + sampler supply; today they connect only through a warm
  start (--from-us), so the polish may change every contact (and cannot create a grasp that is not in its start).
- Plan: a mode-fixed backbone option: map the sampled schedule (slot geom <-> object, per stage) onto MuJoCo's contact
  candidates; force zero on the lifted variables of unscheduled robot-object pairs; contact required (gap 0, force in the
  cone) on scheduled ones; warm start from the IK trajectory. Scoping the hooks in mujodico/trajopt/_src first.
- traj_opt.py, cube s40, first candidate (grasp regions [f, 2, f, 7]): 456 vars, 1100 constraints, 150 IPOPT iterations (cap) in 825 s, violation 0.006, planned lift to z 0.0998; honest rollout final 0.68 (not lifted). Nearly consistent plan, slow, does not transfer.
- **Mode-fixed backbone, first version** (scripts/auto/mode_patch.py; enabled by MODE_SCHED=<npz> in geo/plfv_geo.py;
  geo/fpjmr_geo.sh = fpjmr.sh through run_dump_geo.sh): wraps trajopt.lifted_shooting_transcription for the lifted-IP
  EXPLORATION models only (judge and LFDDP untouched). Appended stage inequalities, by time t = x[clock] (held 'H' task):
  scheduled slot -> sum of normal forces over its robot-object rows >= MODE_FMIN (0.1 N); unscheduled robot-object rows ->
  normal force <= MODE_EPS (0.02 N); trivially satisfied otherwise. Contact rows <-> geom pairs as in fric_patch.
  Schedule + warm start: auto/gen_sched.py (best whole grasp passing IK + refinement; controls with force feed-forward).
  Driver: auto/mode_run.sh (GripperCubeLiftH, honest law, fpjmr quick, --from-us warm start). Cube s40 schedule: pad0
  (left jaw) + padr0 (right jaw) from knot 4 on. Patch active: 4 slots, 8 robot-object rows. Arms MODE1 (schedule +
  warm start) vs WS1 (warm start only) running on H100 7473609.
- First runs crashed in setup (both arms): fpjmr's planning model GripperCubeLiftM03 has no clock joint; held planning model
  GripperCubeLiftM03H passed via PLAN_MODEL. Then MODE1 0.631 vs WS1 0.6385 (both untouched-level), but with the solver
  export cache ON (EXPORT_PATCHED=1 from the wrapper chain): the cache key may not include auto/mode_patch.py or
  MODE_SCHED, so the comparison is not trustworthy. Rerun with EXPORT_PATCHED=0: MODE2 / WS2.
- Cache-free rerun: MODE2 (schedule + warm start) 0.6385, WS2 (warm start only) 0.6385: both untouched.
- **Oracle check (scripts/auto/oracle_sched.py): the sampled schedule is sufficient.** Solved seed-40 rollouts: PXMY (final
  0.0023) uses pad0 + padr0 from 0.6 / 0.75 s (knots 3-4) = the sampled schedule (pad0 + padr0 from knot 4); P2G3 (0.0015)
  uses all four pads from 0.8-0.9 s. So the failure is downstream of the schedule (warm start that knocks the cube, or the
  patch not being satisfied in the exploration). Ablation MODE3 = schedule, no warm start (backbone default init): running.
- MODE3 (schedule, backbone default init, no warm start): 0.6315, not lifted. The exploration's true-law goal value stays
  at the untouched 0.638 throughout. Note: the plain backbone also fails this seed (LFJr 0.546); it is a hard seed.
- Suspect: the force-only condition (scheduled pad >= 0.1 N) can be met by the smoothed law's far-field tail with the pad
  still millimetres away (contact smoothing during exploration), so no real contact forms. Next: dump the exploration's
  final iterate (per scheduled pad and stage: lifted force and actual gap); add a gap condition (scheduled pad's min gap to
  the object <= ~1 mm, from efc_pos as in lpec_step.gapf) to mode_patch.py; rerun s40 with / without warm start.
