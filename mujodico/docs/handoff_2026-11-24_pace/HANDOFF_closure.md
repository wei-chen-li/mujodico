# Grasp discovery by closure smoothing: plan (2026-11-24)

Status: **plan only.** Nothing in this document has been run in the real solver. The only evidence produced
so far is a 2D kinematic toy (section 3). Background and all earlier results are in `NOTES.md` (this folder)
and `../handoff_2026-11-23_bench/HANDOFF_bench.md` sections 5.3–5.7.

All paths are relative to this folder (`mujodico/docs/handoff_2026-11-24_pace/`) unless they start with `../`.

## 1. The problem and the idea

PLF-V solves the gripper tasks from late witness prefixes (50–80% of the witness, seed 0), and solves the cube
lift from a pre-grasp within about 5 cm. It fails in two places:

- **Far-start discovery.** From the real start (wrist 15 cm up, cube up to 14 cm away) the cube lift is 0/5
  with no prior (0/15 on the earlier model variants). The smoothed contact law gives a flat or repulsive
  gradient there, because a distant pad can only push the cube down or away.
- **The close-and-lift window.** Stack, peg, drawer and leg fail even when the witness approach is given. The
  solver leaves the pre-grasp and drags the object instead; the grasp is dropped before it pays off.

The smoothed contact law rewards *any* contact: each contact alone gets credit for pushing. A grasp is a
property of the whole contact set: the robot can push the object in every direction, including directions
the task does not ask for. The idea is to smooth on that property.

Three constraints from the user apply to everything below:

1. No random sampling and no informed initial guesses.
2. No cost term that prescribes which robot parts touch which object, or which object to grasp.
3. An uninformed, annealed cost that encourages grasping in general is acceptable.

## 2. Design rules taken from the earlier negative results

| Rule | Evidence |
|---|---|
| Put the term on the physical model. Do not relax the dynamics. | Free virtual forces, adhesion and per-face candidate forces all collapsed at hand-off: letting go was the cheapest way out of the relaxation. |
| Give no credit for one-sided contact. Score the worst wrench direction, not the task's direction. | Configuration-space smoothing and per-face forces followed the shove. With friction above 1, one pad on a side face can supply lift. Toy: lift-only demand 0/16. |
| The term must be near zero, with near-zero gradient, at a real grasp and while carrying. | The centroid reach term had this property and its solved runs needed no hand-off step. |
| Blur the object's geometry at coarse levels. | Toy: true box normals alone 0/16; normals toward the object's centre 14/16. |
| Take robot parts and objects from the contact list and the cost only. | User constraint 2. |

## 3. Evidence so far: the 2D toy

Script: `scripts/closure_toy.py`. Raw output: `results/closure_toy.txt`.

Setup: plane (x, z); a 5 cm cube on a table; a gripper with two independently moving pads on a horizontal
jaw axis; state = wrist x, wrist z, two jaw openings. No dynamics: plain gradient flow (Adam) on a potential
plus a penetration penalty. 16 starts: 12 from 15 cm above (8 with open jaws, 4 with one jaw nearly closed),
4 beside the cube at table height. The cube offset is along the jaw axis, which is the hardest direction.
"Straddle" means the pads end on opposite faces within 1 cm.

| Potential | Straddle | Where it fails |
|---|---|---|
| Per-pad sum reach | 0/16 | Side-hug with closed jaws (same as run R10 in `NOTES.md`) |
| Centroid reach | 12/16 | All 4 table-height starts: blocked beside the cube |
| Closure, lift direction only | 0/16 | Both pads on one face |
| Closure, worst direction, default ladder | 14/16 | 2 table-height starts on the −x side |
| — same, normals toward the centre at every level | 14/16 | same 2 |
| — same, true box normals at every level | 0/16 | everywhere |
| — same, exponential kernel instead of rational | 14/16 | same 2 |
| — same, one fixed level (5 cm, centre normals), no ladder | 14/16 | same 2 |
| — same, one fixed level (2 cm, 30% centre normals) | 13/16 | 3 table-height starts |

What the toy does and does not show:

- It supports the two design rules "worst direction" and "blurred geometry".
- It suggests the kernel shape and the ladder are not critical for reaching a straddle.
- It over-predicts. Centroid reach is 12/12 from above in the toy and 4/10 in the real solver. The toy says
  nothing about dynamics, grip force, lifting, or the solver.
- The two −x failures are unexplained (the +x mirror starts succeed). Stage 1 checks whether this is an
  artefact of the direction set.

## 4. Method A: closure term

### 4.1 Definition

For each free body `o` that has at least one contact pair with a robot geom in the model's contact list, let
`I_o` be those robot geoms. `scripts/reach_patch.py` (`reach_spec`, `_robot_bodies`) already extracts this
set. For each geom `i` in `I_o`:

```
p_i   geom centre (forward kinematics)
c_o   object centre of mass
x_i   closest point on the object to the geom (from the MJX pair: pos, dist, frame)
y_i   = c_o + g * (x_i - c_o)          g in [0, 1]: geometric blur. g = 0: object is a blob at its COM.
                                        g = 1: the true closest point.
n_i   = unit(y_i - p_i)                 push direction on the object
d_i   gap, clipped at 0
a_i   = l^2 / (l^2 + d_i^2)             activation; l = length scale. Heavy tail, no cutoff.
e_ik  = unit(n_i + mu_i * t_ik)         4 friction-pyramid edges; mu_i from the pair
```

Soft support of the reachable force set in direction `u`, and the closure value:

```
h_o(u) = sum_i  a_i * tc * softplus( softmax_k(u . e_ik) / tc )
q_o    = -ts * log mean_u exp( -h_o(u) / ts )        u over a fixed set D of unit directions
s_o    = q_o / (q_o + q_ref)                         closure score in [0, 1)
```

`q_o` is a smooth version of the Ferrari–Canny epsilon metric with distance-weighted contacts. It is positive
only when the active contacts can push in every direction of `D`.

Stage cost added to the planning objective:

```
l_clos(x) = w * sum_o  omega_o(x) * (1 - s_o(x))
```

Defaults for the first implementation: `D` = 26 force directions in 3D (axes, face diagonals, cube corners);
`tc` = 0.1; `ts` = 0.05; `q_ref` = 0.3; `l` from the ladder {10, 5, 2, 1} cm. The toy used `tc` 0.1 and
`ts` 0.05.

### 4.2 Three choices to settle by experiment

**Geometry tier.**

- Tier A0 (first): `g = 0`, and the gap from kinematics only, `d_i = max(|p_i - c_o| - r_i - rho_o, 0)` with
  `rho_o` the object's smallest half-extent read from the model. This needs forward kinematics only, exactly
  like `reach_patch.py`, so its derivatives are known to work inside both PLF-V stages.
- Tier A1: `g = 0` but the gap from the MJX pair distance. Needs collision inside the cost.
- Tier A2: `g` raised toward 1 as `l` shrinks. Needed if elongated objects (peg, leg, tool handles) are
  grasped poorly by the blob model, where a straddle away from the COM scores low.

**Force-only or full wrench.** Start with forces in 3D. A 6D wrench version adds `r_i x e_ik / rho_o` to each
edge and uses directions in 6D. Two frictional point contacts cannot resist torque about the line joining
them, so the 6D worst direction may be dominated by that torque on a parallel jaw. Treat 6D as an ablation.

**Object weight `omega_o`.**

- W1 (first): `omega_o = 1`. In all 10 benchmark tasks the robot's contact pairs name exactly one free body
  (cube A; the peg; the tool), because the contact lists were trimmed to 16 contacts. So W1 cannot pick the
  wrong object there, but for that same reason these tasks do not test object selection.
- W2: `omega_o = e_o(x) / e_o(x_0)`, the object's own stage-cost error. Objects already at their goal get no
  weight, and release at the goal is free. This is the selection rule to test with a distractor (E6.2).
- Tool chains (hammer drives nail: the hammer is not scored) need demand passed through the contact graph.
  Not designed. With W1 the question does not arise on the current tasks.

### 4.3 Annealing and hand-off

`stage_cost(x, w, params)` receives `TranscriptionParams` (Q, Qf, R, goal, …), which has no slot for a
level-dependent weight, and the functions are jit-compiled. Three ways to anneal, in order of effort:

1. **Fixed weight.** As the reach runs did. Acceptable if the score saturates at a grasp.
2. **Two-phase hand-off.** Phase 1: PLF-V with the term on. Phase 2: unmodified PLF-V started from the
   phase-1 plan with `--from-us`. The final result then comes from the unmodified method and cost.
   Wrinkle: PLF-V saves the *incumbent* (best true metric), which may be a no-grasp plan when phase 1 has
   grasped but not finished. Phase 1 must also save its final working plan. Check where `u_inc` is written
   (`lfddp_v.py` near line 996) and add a second file in the bench copy `lfddp_v_bench.py`.
3. **Ladder-coupled.** Pass `(w, l, g)` as jit arguments tied to the smoothing level. Needs an edit to the
   bench copy of the solver. Do this only if the two-phase result shows the sharp switch loses grasps.

In the single-shooting harness (stage 2) the objective is ours, so a full ladder is trivial there.

### 4.4 Implementation

- `scripts/closure_patch.py`: same structure as `reach_patch.py` (wraps `stage_cost` of
  `LiftedMultipleShootingTranscription`). Environment: `CLOSURE_W`, `CLOSURE_ELL`, `CLOSURE_G`,
  `CLOSURE_OBJ=uniform|err`, `CLOSURE_DIRS=force|wrench`. Hook in `../handoff_2026-11-23_bench/scripts/plfv.py`
  next to the `REACH_W` hook. Requires `IPPAS_EXPORT=''` (the export cache does not see patches).
- The closure function itself goes in `scripts/closure.py` so the kinematic check, the single-shooting
  harness and the patch share one implementation.
- LFDDP takes `jax.hessian` of the stage cost (`lfddp_v.py` line 146). The closure term is not convex, so its
  exact Hessian is indefinite. Start with the exact Hessian and watch the regularization and step acceptance
  against the baseline. Fallback F5 covers a positive-semidefinite replacement.

## 5. Method B: object transmission (manipulability) term

Method A is kinematic. It does not see grip force or friction margin, and it cannot tell a touching pinch
from a holding one. Method B measures whether the object actually responds to the robot in the smoothed
dynamics.

```
f(x, u)      one step of the smoothed full law (trans.true_step, as ilqr.py --law full)
x_k(delta)   state after k steps from x with controls u + delta held        (k = 2 first)
T_o(x, u)    = d(object o twist in x_k) / d(delta)                           6 x nu
m_o          = soft-min singular value of T_o (rotations scaled by rho_o)
l_man(x, u)  = w_m * sum_o omega_o * (1 - m_o / (m_o + m_ref))
```

The gradient of `m_o` is made of second derivatives of the dynamics. These are the close × lift cross terms
that `HANDOFF_bench.md` identified as invisible at first order: closing the jaws raises the object's response
to wrist lift.

Limits known in advance:

- Near-field only. Transmission is zero beyond the contact law's far-field tail.
- Cost: about `nu` forward tangents through `k` steps per knot, then one reverse pass. LFDDP's Hessian of this
  term would need third derivatives, so the term is used gradient-only (stage 4 says where).
- The linearization is symmetric in sign. A preloaded one-sided contact can look bilateral. `k >= 2` and the
  probe in E4.1 check this.

The top right-singular vectors of `T_o` are the joint-space directions that move the object most. On the
Allegro hand they are emergent synergies; E6.3 measures this.

## 6. Method C: negative-curvature step (no cost change)

At a first-order stall the Hessian of the smoothed single-shooting objective may still have a negative
eigenvalue along "close and lift together". DDP regularizes that direction away. Method C computes the most
negative eigenvector with Lanczos on Hessian-vector products and line-searches along it. It is deterministic
and changes neither cost nor model. It cannot help where the objective is flat at every order (far field
beyond the cutoff).

## 7. Hypotheses

| # | Hypothesis | Tested by | Falsified if |
|---|---|---|---|
| H1 | On the real 3D gripper model, gradient flow on the closure term from the task's real starts ends in a straddle. | E1.1 | fewer than 16/20 starts straddle at the best setting |
| H2 | Worst-direction scoring and blurred geometry are both necessary. | E1.2 | lift-only or true-normal variants do as well as the default |
| H3 | Adding the term makes the far-start cube lift solvable by single shooting, which has no signal without it. | E2.1 | 0 solves in 20 seeds at every weight |
| H4 | In PLF-V the term solves the far-start cube lift clearly more often than the centroid reach term. | E3.1 | not above centroid on the same 20 seeds |
| H5 | Removing the term (phase 2) does not lose the grasp. | E3.2 | phase 2 returns to a no-grasp plan in more than a quarter of the hand-offs |
| H6 | Holding closure through the horizon fixes the close-and-lift window on stack and peg. | E3.3 | no change from baseline with the witness pre-grasp given |
| H7 | The transmission value separates a grasp from one-sided contact, and its gradient with respect to the grip is positive at the pre-grasp where the cost gradient is about zero. | E4.1 | either part fails |
| H8 | Adding the transmission term fixes what H6 does not. | E4.2, E4.3 | no gain on stack or peg |
| H9 | A negative-curvature direction with close-and-lift content exists at the stalled pre-grasp plan. | E5.1 | smallest eigenvalue is not negative, or its direction is a shove |
| H10 | The same term, unchanged, produces multi-finger closure on the Allegro tool tasks. | E6.1 | no closure reached on hammer or screwdriver |
| H11 | The term does not break the pushing gate. | E6.4 | gate below 88/90 |

My own confidence: H1–H3 likely; H4 and H5 probable; H6 uncertain (reach plus pre-grasp was 0/2 on stack);
H7 plausible; H8–H10 open.

## 8. Experiments

Conventions: true-law metric, success below 0.01, as everywhere in this project. PLF-V runs use
`../handoff_2026-11-23_bench/scripts/run_plfv.sh` through `scripts/node_queue.sh` with one job line per seed
(`[ENV=..] Task a:b label out.jsonl [flags]`). Cube tasks run without `FULLLAW`; peg, leg, drawer and Allegro
tasks need `FULLLAW=1`. Gripper solves run on CPU nodes at about 7 per 24-core node; Allegro runs one at a time
on an H200 with `MEMFRAC=0.6`. Time estimates below are rough guesses from the 11-24 runs.

### Stage 0: prerequisites (half a day)

**E0.1 Validity guard and grasp detector** (`scripts/plan_check.py`). For any saved plan, roll out the true
law and report:

- maximum object speed and angular speed (flag above 2 m/s or 15 rad/s; the 29 valid gripper plans stayed
  below 1.56 m/s and 10 rad/s);
- `held(k)`: two robot geoms within 2 mm of the object whose contact normals have dot product below −0.5;
- `carried`: `held` at every step where the object is more than 1 cm above its start height;
- the closure score `s_o` along the plan.

Every result row below is reported with these. A solve that is not `carried` on a lift task is listed
separately, not as a success.

**E0.2 Baselines on the same seeds.** GripperCubeLift seeds 0–19: no prior (label B0; have seeds 0–4, 0/5) and
centroid reach w 30 (label C30; have seeds 0–9, 4/10). Rerun the missing seeds so stage 3 is paired.

**E0.3 Unit tests for `closure.py`.** (a) Reproduce the toy numbers when restricted to the plane. (b) Along the
CubeLift witness the score rises to above 0.7 at the grasp and stays there while carrying. (c) Gradient and
Hessian are finite at 1000 random states including pads touching and inside the object. (d) Timing of
gradient plus Hessian per knot against the unpatched stage cost.

### Stage 1: kinematic landscape on the real model (CPU, minutes)

`scripts/closure_kin.py`: objects frozen at their start pose; variables = the robot's actuated joints;
minimize `l_clos` plus a penalty on negative pair distances and joint ranges; Adam; no dynamics.

**E1.1 Straddle rate.** GripperCubeLift, GripperPegInsert, GripperDrawer, GripperLegTwist, real starts, seeds
0–19, tier A0, ladder `l` = 10, 5, 2, 1 cm. Measure: `held`-style detector at the end (opposing geoms within
5 mm). Pass: at least 16/20 per task. Also run the 16 toy-like starts in 3D to see whether the −x asymmetry
survives a symmetric direction set.

**E1.2 Ablations** (CubeLift and PegInsert only): lift-direction only; `g = 1` throughout; A1 and A2 tiers;
force versus wrench directions; fixed single level versus ladder; `D` with 14 and 74 directions.
Expected: lift-only and `g = 1` fail. Outcome fixes the defaults for stage 2.

**E1.3 Allegro preview.** AllegroHammer and AllegroScrewdriver starts. Measure whether the flow closes
several fingers around the handle, and the share of joint-motion variance in the first two principal
components.

If E1.1 fails on the cube: section 9, F1. If it passes on the cube but fails on the peg or leg: move to tier
A2 before stage 2 for those tasks.

### Stage 2: single shooting with the term (CPU, about 1–5 min per seed)

`scripts/closure_ssqn.py`: the `SSQN` class of `../handoff_2026-11-23_bench/scripts/ssqn.py` (L-BFGS-B on the
smoothed full-law rollout, true-law read-outs) with `l_clos` added per knot. Ladder per level
`(sigma, l, g, w)`, first guess: `(1, 10 cm, 0, w0)`, `(1, 5 cm, 0, w0)`, `(1, 2 cm, 0, w0/3)`,
`(0.1, 1 cm, 0, w0/10)`, `(0.01, –, –, 0)`, `(1e-3, –, –, 0)`. From all-zero controls.

The history matters here: without the term, single shooting from the far start ends at 0.60–0.64 (no signal),
and from a pre-grasp it needed a far-field margin of at least 3 cm to close.

**E2.1 Far-start cube lift.** Seeds 0–19, `w0` in {0.3, 1, 3}, far-field margin 1 cm and 5 cm. Measure:
solved, `carried`, level at which `held` first becomes true, final score. Pass: at least 10/20 at the best
setting with `carried` true.

**E2.2 Ablations at the best setting**, seeds 0–9: fixed weight with no ladder; lift-direction only; W2 weight.

**E2.3 Close-and-lift window.** GripperCubeStack and GripperPegInsert from all-zero controls and from the
witness pre-grasp inits in `results/inits/` (diagnostic only), seeds 0–4.

Reading: stage 2 separates "does the term create the grasp in the dynamics" from "does PLF-V use it". A pass
here with a fail in stage 3 points at the solver (F3), not the term.

### Stage 3: PLF-V with the term (CPU nodes; about 4–6 node-hours per 60 solves)

**E3.1 Far-start cube lift.** GripperCubeLift seeds 0–19, fixed weight in {0.3, 1, 3} (labels K03, K1, K3) at
the stage-2 defaults. Compare with B0 and C30 on the same seeds: counts, paired wins and losses, time,
iterations, LPEC rounds, validity and `carried`. Decision gates, not significance claims: "works" = at least
10/20 valid and carried; "better than centroid" = at least 5 more solves than C30 on the same seeds; confirm
any such gap on seeds 20–39 before relying on it.

**E3.2 Hand-off.** For every K run, phase 2 = unmodified PLF-V with `--from-us` from the phase-1 working plan
(labels K1h, …). Measure: solved, and whether `held` survives. Also phase 2 on phase-1 *misses* that reached
`held`: this is the case the two-phase scheme exists for.

**E3.3 Close-and-lift window.** GripperCubeStack, GripperPegInsert, GripperDrawer, GripperLegTwist, seeds 0–4,
best weight, from scratch and from the witness pre-grasp (diagnostic). Baselines exist: all miss, with the
same values from scratch and from the pre-grasp. Measure in addition: fraction of the horizon `held`, and
whether the working plan still leaves the pre-grasp.

**E3.4 Cost of the term.** Seconds per iteration, share of Gurobi rounds, and LFDDP regularization level
against B0.

After every miss, classify the failure with the table in section 9 before changing anything.

### Stage 4: transmission term (CPU; probe first)

**E4.1 Probe** (`scripts/trans_probe.py`, no optimization). States: along the CubeLift and CubeStack witnesses
at hold, pre-grasp, mid-close, grasped, lifted; plus a one-sided push and a top press taken from failed plans.
For `k` in {1, 2, 3} report the singular values of `T_o`, `d m_o / d u`, and the cost gradient for comparison.
Line-scan `m_o` along the witness closing segment. Pass: grasped value at least 10 times the one-sided value
in the weakest direction; grip component of the gradient positive at the pre-grasp; scan free of jumps larger
than its overall rise.

**E4.2 Single shooting.** Add `l_man` to `closure_ssqn.py` (gradient only, which is all L-BFGS needs). Stack
and peg from the pre-grasp and from scratch, seeds 0–4, with and without `l_clos`.

**E4.3 PLF-V.** Only if E4.2 gains. Needs an edit to the bench solver copy so the term's gradient is added to
`lx`, `lu` without a Hessian. Same tasks as E3.3.

### Stage 5: negative-curvature probe (CPU, under an hour; can run alongside stage 1)

**E5.1** (`scripts/negcurv_probe.py`). On the `SSQN` objective at: the CubeStack pre-grasp hold plan, the
CubeStack PLF-V stalled plan, the CubeLift far hold plan. Lanczos (`scipy.sparse.linalg.eigsh`, smallest
algebraic) on Hessian-vector products at sigma 1 and 0.1. Report the smallest eigenvalues, the
per-actuator and per-time content of the eigenvector, a line search along both signs, and the true metric at
the best point. Pass: a negative eigenvalue whose direction contains grip and lift and whose line search
lowers the objective by more than 5%.

**E5.2** Only if E5.1 passes: an escape step at LFDDP stalls in the bench solver copy; stack and peg seeds 0–4.

### Stage 6: generality (after stages 3–4 give a working setting)

**E6.1 Allegro.** Prerequisite: the true-law blow-up seen on AllegroHammer is diagnosed and E0.1's guard is in
place. Then AllegroHammer and AllegroScrewdriver, seeds 0–1, with the same term and no changes. Measure
closure reached, validity, and whether the tool is carried rather than tossed.

**E6.2 Object selection.** A CubeLift variant with pad–cube B contact pairs added (20 contacts). W1 against
W2. Pass: W2 grasps A in every solved run; expect W1 to be drawn to the nearer cube.

**E6.3 Emergent synergies.** On E6.1 plans: principal components of the finger-joint trajectories during
closing, and the alignment of the top right-singular vectors of `T_o` with them.

**E6.4 Gate.** If the term is to be on by default: the 90-seed gate (`../handoff_2026-11-22/scripts/vgate.sh`)
with the term on. The baseline is 90/90. A single pusher cannot reach closure, so the term acts there as a
constant pull toward the object; that is the thing to watch.

## 9. When things go wrong

### 9.1 Failure classes (from E0.1 on the final working plan and the incumbent)

| Class | Signature | First response |
|---|---|---|
| T1 No approach | minimum pair distance stays above 3 cm | raise `w`; larger first `l`; confirm the gradient sign with a probe as in `scripts/smooth_probe.py` |
| T2 One-sided | pads near the object, score below 0.3, normals not opposed | F1 |
| T3 Straddle, no close | opposed pads, both gaps above 5 mm | smaller final `l`; tier A1 (true gap); far-field margin 3–5 cm |
| T4 Closed, no lift | `held` true, object height unchanged | Method B (stage 4); F2 |
| T5 Lifted then lost, or rattling | `held` intermittent while lifted; speed spikes | F2; check stage-cost velocity weight as noted in `NOTES.md` |
| T6 Lost at hand-off | `held` in phase 1, not in phase 2 | F4 |
| T7 Invalid physics | speed guard trips | discard; fix the model issue first |
| T8 Solver trouble | NaN, regularization at its cap, step rejection far above baseline | F5 |
| T9 Works in single shooting, not in PLF-V | E2 passes, E3 fails | F3 |

### 9.2 Fallback methods

**F1 Geometry and landscape variants** (for T2). In order: wrench instead of force directions; a longer blur
(keep `g = 0` to a smaller `l`); more directions; add the worst-direction score of the *time-averaged* contact
set over a short window so the two pads need not improve simultaneously. Test each in E1.1 first (minutes),
then E2.1 on 10 seeds. If none passes E1.1 the potential itself is wrong for this geometry: stop Method A on
that task and report.

**F2 Force-aware closure** (for T4, T5). Replace the distance activation by the smoothed law's own normal
force, `a_i = N_i / (N_i + N_ref)`, where `N_i` comes from the contact law evaluated at `(x, u)`. The score is
then high only when the object is actually squeezed, and it sees slip margin through the friction edges
scaled by `N_i`. Costs one law evaluation and its derivative per knot. Test: E4.1-style probe (does it
separate a touching pinch from a holding one), then E2.3. Cheaper than Method B, and a candidate replacement
for it if E4.1 fails on the sign-symmetry issue.

**F3 Single-shooting discovery phase** (for T9). Run the stage-2 harness as the discovery phase and hand its
plan to unmodified PLF-V with `--from-us`. Before adopting, find out why PLF-V does not follow the term:
rerun E3.1 with the lifted interior-point exploration off (`--warm none`) and with the term in LFDDP only.
Test: E3.1 and E3.3 seeds with the two-stage pipeline.

**F4 Gradual removal** (for T6). Implement the ladder-coupled anneal (4.3 item 3) so `w` falls by a factor of
3 per level instead of to zero at once. Test: the E3.2 cases that lost the grasp. If the grasp is still
lost at small `w`, the task cost prefers a non-grasp solution at that level; record the true metric of both
and stop, since that is a property of the task cost and not of the term.

**F5 Hessian handling** (for T8). In order: clip the term's Hessian to its positive-semidefinite part in the
bench solver copy (eigendecomposition at each knot, 42 × 42 on the cube tasks); drop its Hessian
(gradient only); tier A0 if a collision tier was in use. Test: E0.3(c, d) and five seeds of E3.1.

**F6 Closure-priced virtual wrench** (if Method A reaches closure but neither Method B nor F2 turns it into a
lift). Reuse `../handoff_2026-11-23_bench/scripts/vfilqr.py`, replacing its distance price by
`w * (1 - s_o + delta) * |v|^2`. The virtual wrench is then cheap only at a straddle, where closing the jaws
is a small continuous change that lets real contact take over. This is a dynamics relaxation, and three of
those have failed at hand-off, so it is a last resort with that risk stated. Test: the two `vfilqr` cases
(GripperCubeLiftLong seed 2) first; proceed only if the plan at the highest price holds the cube by pinch.

**F7 Negative-curvature escape** (stage 5, independent of the cost terms). Use it if H6 and H8 both fail and
E5.1 passes.

**F8 Stop and ask.** If stack and peg still fail with closure held through the horizon, with transmission or
F2, and with F7, then the missing piece is likely the order of contact modes rather than the grasp. The
options left are a minimal contact-mode step at stalls or windows, both excluded so far. That decision is the
user's.

## 10. Order of work

1. Stage 0 and stage 5 (independent, cheap).
2. Stage 1. Fix defaults. Go on only if the cube passes E1.1.
3. Stage 2 on the cube. Go on if E2.1 passes; otherwise classify and take the matching fallback.
4. Stage 3: E3.1 and E3.2, then E3.3.
5. Stage 4 if E3.3 leaves T4 or T5 failures.
6. Stage 6.

Stop points where the plan should be re-discussed rather than pushed on: E1.1 fails on the cube after F1;
E2.1 passes but nothing in F3 makes PLF-V follow; F8.

## 11. Known risks

- **The contact list already encodes the target.** See W1 in 4.2. E6.2 is the only test of selection.
- **Parallel jaw may gain little over centroid reach.** For two pads and a blob, closure is close to "pinch
  point at the COM". The expected gains are no jaw-closing shift (the centroid failure in run C10 s1), no
  prescription, and holding the grasp through the horizon. E3.1 against C30 measures the first; E3.3 the last.
- **Potential-field local minima remain.** Two toy starts show it.
- **Blob normals on long objects.** Closure scores highest at the COM cross-section. The peg witness grasps
  near an end. Tier A2 and E1.1 on the peg address this.
- **Seed counts are small.** Twenty paired seeds separate 4/20 from 14/20, not 8/20 from 11/20.
- **Compile time.** Each PLF-V process recompiles for 4–5 minutes with `IPPAS_EXPORT=''`.

## 12. Results log

(empty; append dated entries here, one line per experiment id with label, counts and the row file)

### 2026-11-24 (evening, PACE) -- first implementation pass

Code (all in `scripts/`): `closure.py` (term; tiers A0/A1/A2, force/wrench/lift directions, W1/W2; friction CONE support in
closed form instead of a 4-edge pyramid -- identical to the toy's two planar edges in the plane, test (a)),
`plan_check.py` (E0.1), `test_closure.py` (E0.3), `closure_kin.py` (stage 1), `closure_ssqn.py` (stage 2, + `--wman`),
`closure_patch.py` (+ CLOSURE_* hook in `../handoff_2026-11-23_bench/scripts/plfv.py`), `trans.py` / `trans_probe.py`
(stage 4), `negcurv_probe.py` (stage 5), `check_queue.py` / `collect.sh` / `export_plans.sh` / `pyq.sh` (cluster plumbing).
Bench solver copy `lfddp_v_bench.py`: saved plan npz also holds `us_work` (final working plan); behaviour unchanged.
`run_plfv.sh`: log name now includes the seed range (parallel seeds overwrote each other's logs).
Rows: `results/closure/*.jsonl`; PLF-V rows/plans node-local, checked rows copied to `results/closure/*_checked.jsonl`.

- E0.3: (a) cone vs planar 2-edge support max err 2e-6, planar closure value = toy's (1e-10). (b) CubeLift witness s0-2:
  score 0.05 -> 0.87 at the grasp (k31), stays 0.87 while carrying; plan_check: held + carried, valid. (c) 0/1000 non-finite
  grad/Hessian (A0, A1). (d) value+grad+Hessian per knot (CPU): stage cost 13 us, closure A0 353 us, A1 660 us.
- E1.1 (A0, force 26, ladder 10/5/2/1 cm), straddle from real starts: CubeLift 20/20, toy-like 3D starts 16/16 (no -x
  asymmetry), Drawer 17/20, Peg 5/20, Leg 5/20.  Peg failures: all pads on ONE face spread along the long axis (blob normals
  diverge, s 0.67); Leg: corner straddle (perpendicular faces, blob s 0.87).  Wrench directions: Peg 20/20, Leg 13/20,
  Drawer 20/20, CubeLift 20/20 (toy-like starts 10/16).
- E1.2 (CubeLift / Peg, 20 seeds): lift-only 0/20 / 0/20; g=1 (true normals) 19/20 / 3/20; A1 20/20 / 7/20; A2 ladder
  20/20 / 12/20; wrench 20/20 / 20/20; fixed 5 cm 20/20 / 1/20; 14 dirs 20/20 / 19/20; 74 dirs 20/20 / 4/20.
  -> H1 passes on the cube.  H2 only half: worst direction necessary; blur NOT necessary on the cube in 3D (toy said it was).
- E1.3: AllegroHammer 5/5, AllegroScrewdriver 5/5 straddle (opposed geoms within 5 mm); PCA share not computed yet.
- E2.1 (closure_ssqn, seeds 0-19, w0 {0.3,1,3} x ffm {1,5} cm): 0/120 solved.  The term brings the pads to a pre-grasp
  straddle (jaws open, ~9 mm gaps) at the sigma-1 levels; no closing; at sigma 0.1 with w0/10 the plan flails.  held
  reached on 6/20 (S1f1) and 10/20 (S3f1) seeds, mostly at level 3; lifted-then-lost (T5).  Harness sanity: from the
  WITNESS PRE-GRASP single shooting is 0/3 without the term and 0/3 with it (PLF-V: 2/2) -> the harness, not the term, fails
  at close+lift (class T9 situation).  H3 falsified for this harness.
- E4.1 (transmission, CubeLift/Stack witness states): k=1: grasp/one-sided 1e5 but zero grip gradient at the pre-grasp
  (beyond the contact tail); k=2: ratio 81 (sigma 0.1: 88), closing gradient at the pre-grasp positive where the cost
  gradient is ~0, scan jump 0.18 vs rise 0.22 -> PASS; k=3: one-sided >= grasped (ratio 0.86) FAIL (sign symmetry).
  ffm 5 cm: stronger gradient but ratio 3.2.  H7 holds at k=2, ffm 1 cm.
- E5.1: negative curvature everywhere; CubeStack pre-grasp: eigvecs grip 0.61 + wy 0.28 (no lift), smoothed J -15..57%
  but true metric worse; stalled PLF-V plans: shoves (wx/wy); far hold: flat (eig -0.15, no descent).  H9 falsified (F7 off).
- E0.2 (CPU, same seeds): B0 0/18 (s14 crashed, s16 running), C30 3/19.
- E3.1 (PLF-V V15 + closure, A0 force, ell 5 cm fixed, CubeLift s0-19; 1 row each pending): K03 7/19, K1 4/17, K3 1/17.
  Plan check (48 checked): solved + held at the end + valid: K03 5, K1 2, K3 1; strictly carried: K03 1 (s4).  The other
  solves are real opposed-pad grasps that lift, drop and re-grasp 2-3 times before the final lift (T5, vmax 0.7-1.1 m/s).
  Misses at higher w end at 0.638 = do nothing (no true read-out ever beat holding).  Gates: not "works" (7 < 10), not
  "better than centroid" (+4 < +5).  Running: K01 / K003 sweep, E3.2 hand-offs, E3.3 (X03), E4.2.
- 18:53 update.  E3.1 final (20 seeds): K03 7, K1 4, K3 1; checked: solved+held at end+valid K03 5 / K1 3 / K3 1; strictly
  carried K03 1; 0 invalid.  Sweep (partial): K003 (w 0.03) 6/16, K01 2/14 -> not monotone; 0.03-0.3 all above B0 0/19 and
  C30 3/19; w 3 hurts.  E3.2 hand-offs (phase 2 = unmodified PLF-V from us_work): K03h 7/16 (kept 6, lost 1 = s11 whose
  us_work was already 2.38, gained s1), K1h 7/17 (kept 4/4, gained s1, s7, s9), K3h 2/16 (kept 1, gained s7) -> H5 holds
  (1 loss in 12 hand-offs).  E3.3 CubeStack w0.3: 0/4 scratch, 0/4 pre (0.40-0.77) -> no sign of H6 so far.
  E3.3 peg/drawer/leg: every queue OOM-killed at the 42 GB allocation limit (3 FULLLAW wrench solves per node); relaunched
  one per allocation (queue e33b).  E0.2 C30 s17 also OOM-killed (requeued, C30r).  E4.2 transmission single shooting:
  ~1 h+ per run (nested forward-mode Jacobians), first rows shove the cube (true 7-27).
  Closure patch now switches itself OFF (no crash) on tasks whose objects are not free bodies (planar gate tasks).
- 19:15 update.  Sweep final (CubeLift s0-19): w 0.03 7/20, 0.1 5/20, 0.3 7/20, 1 4/20, 3 1/20 (B0 0/19, C30 3/19).
  Per-seed solves barely overlap across weights (0.03 vs 0.3 share s7 only); union over all closure settings and
  hand-offs = 17/20 seeds (never: s5, s17, s18) -> the term redirects PLF-V into a different basin rather than guiding
  it reliably; the honest per-run rate is ~35%.  Plan check of all 88 H200 plans: 0 invalid, 0 strictly carried (solves
  end held but drop-and-catch on the way); hand-offs keep the grasp but do not remove the juggling -> juggling is a
  property of the task cost / solver, not of the term.  H200s released after copying (archives in results/node_archives,
  checked rows in results/closure/e3{1,2}_checked.jsonl, plans in results/closure/plans_e3{1,2}/).
  Design note for the next (model-level) direction: DESIGN_coupled_ff_friction.md.
- 21:45 update.  Baselines final: B0 0/20, C30 3/20.  Hand-offs final: K03h 7/20, K1h 7/20, K3h 4/20.
  Polish (P03: the 7 solved K03 plans, unmodified PLF-V, --stop-tol 1e-6): 7/7 stay solved, held fraction up (s19 0.57->0.80,
  s12 0.47->0.69, s7 0.33->0.57), but 0 strictly carried, vmax 0.75-1.1 m/s, and s4 LOST its steady carry (incumbent
  chosen by the terminal metric only).  Score fix (K03f: CLOSURE_SOFTMIN=lse, CLOSURE_TIER=A1, w 0.3): 7/20 (= K03), solved
  seeds overlap K03 only on s2, s19.
  E3.3 (peg/drawer/leg, w 0.3, wrench dirs; 10 solves were killed by my queue move at ~19:50 and rerun): so far Drawer X03p s2
  SOLVED 0.0029 (valid; no pinch at any step: solved without a grasp), all other finished rows miss (peg ~1.05, leg ~3).
  E4.2 transmission single shooting stopped (no run finished in 2.5 h).
- Coupled far-field friction (DESIGN_coupled_ff_friction.md), implemented as scripts/ffsq_patch.py (FFSQ_K0 hook in plfv.py):
  F0 (test_ffsq.py) passes after fixing eps_ref (solver smoothing = transcription.contact_smoothing = task x 0.01): at a 1 cm
  straddle, no lateral push; wrist up 2 cm drags the cube up (v_z 0.006 -> 0.088 m/s); d v_z/d u_wz 0 -> 5.3, d v_z/d grip
  0 -> -0.40; same-side pads and the true law unchanged.  F1 (probe_ffsq.py): far and half-approach gradients identical to
  baseline (squeeze needs opposed pads); at the pre-grasp |g|/J 9e-4 -> 1.2 and true 0.638 -> ~0.5 along -g, but -g is ~100%
  wrist lift, ~0 grip (lift from a distance; ell 1-2 cm / margin 2 mm do not change this).
  F3 PLF-V CubeLift s0-19, no cost term: FF1 0/19, FF3 0/18, FF1s (ell 1 cm, m 2 mm) 0/20.  Miss classes: 44/57 one-sided
  (B), 9 no approach, 1 near miss (FF1s s7 0.062: straddle only at k46).  The squeeze never engages because PLF-V never gets
  pads onto opposite faces.  KFF1 (squeeze + closure w 0.3) running.  GIF gallery (private artifact) updated.
- 23:40 implementation pass (user request): homotopy, LPEC screening, extended LPEC, refinement smoothness, flag tests.
  * Mechanistic probe of the miss classes (scripts/interp_barrier.py, results/closure/interp.jsonl): planning objective
    along the straight control-space line stalled plan -> witness at sigma 1/0.1/0.01.  A: flat (first-step slope ~0.07 on
    J ~65; s8 barrier +2, s16 monotone at sigma 0.01) = plateau.  B: s0 near barrier-free (plateau); s5/15/18 uphill at
    once, true metric spikes 4-24 along the line = contact-pinned local minimum.  D: uphill; the same plan costs 3-4x more
    at sigma 1 than at 0.01 (coarse smoothing misjudges a held grasp).  E (s10): stalled plan's objective at fine sigma
    (27.5) < witness (29.4): the cost prefers early lift + moving end.  Score fix (K03f) moved misses B 4->3, D 4->2 but
    A 4->7 (one-contact credit was part of the approach pull).
  * Juggling stats over all 58 solved plans (juggle_stats.py): 37 drop at least once, 47 have >= 4 wrist reversals
    (>= 1 cm), 57 re-close the grip, 7 hold >= 90% of lifted steps; peak cube speed median ~0.8 m/s (witness 0.15).
  * LPEC cost today (148 archived runs): MILP+QP median 11 s, re-solve after a step median 172 s, 42% of run time in LPEC
    rounds, 65/412 accepted.  Screening the RAW step's true goal would drop 64/65 accepted rounds (median raw/after 2.96),
    so screening = early-abort re-solve: LPEC_PROBE iterations, continue only if already tau-better than the pre-round best.
  * Code: util.TranscriptionParams.aux_w (default 1) + lifted transcription sets it; closure_patch multiplies its weight
    by params.aux_w; lfddp_v_bench.py: HOMO_P/HOMO_SREF/HOMO_MAX (aux_w = clip((sig/sref)^p, 1, max) via Pof(boosts, sig)
    at every P use, IP included), LPEC_PROBE (early abort), LPEC_EXT=1 -> scripts/lpec_step_ext.py (robot-object pairs:
    candidate press for open contacts with gap < LPEC_DCAND 2 cm; release binaries for active contacts; MIP start = zero
    step; use --lpec-solver grb); run_plfv.sh: job-line flags override the fixed BASE/CLS/V15 ones; smooth_patch.py
    (SMOOTH_JV joint-velocity, SMOOTH_OV object-speed hinge above SMOOTH_VMAX) hooked in plfv.py.
  * Smoke (K03 s5 stalled plan, homotopy + ext LPEC + probe 40): round 0 0.56 -> 0.465; ext LPEC first had 115 binaries
    and NO feasible MILP point in 60 s (fixed with the MIP start); then 2 rounds, 115 branches (23 release), MILP chose no
    press / no release, steps rejected; ~120-180 s per LPEC step.
  * Running: flag tests L10 (ell 10 cm) / IT (--handoff-from iterate) / ACC (--v-level acc) at w 0.3; refinement R1/R10
    (SMOOTH_JV 1/10, SMOOTH_OV 10, vmax 0.3) on the 14 solved K03/K003 plans; HOM (w 0.03, HOMO_P 1, sref 0.01, max 100)
    on 2 H200; HOMX / KX / KS (homotopy+ext LPEC+probe 150 / K03+ext LPEC+probe / K03+probe only) on 5 CPU slices; F2.
- 00:40 results (CubeLift s0-19, w 0.3 unless noted; K03 = 7/20): L10 (ell 10 cm) 6/20; ACC (--v-level acc) 5/20; IT
  (--handoff-from iterate) 2/20 (worse); HOM (homotopy, w 0.03 fine / 3 at sigma 1) 4/20; KX (ext LPEC + probe 150) 3/18;
  KS (probe 150 only) 2/16; HOMX 1/17.  Refinement (SMOOTH_JV 1/10, OV 10): returned plans unchanged (incumbent =
  best terminal metric); working plans: drops 1.43 -> ~0.8, wrist reversals and peak speed unchanged, 6/14 lose the solve.
  Pooled over 16 closure-family arms: 66/268 = 25% of runs solve; every seed solved at least once (s16 1/10 .. s7 8/16).
  KEY: all 7 K03 solves (and 17/23 over K03/K1/K003/K01) came out of an LPEC round's re-solve (t_round 60-390 s), so the
  150-iteration early abort cut exactly the productive rounds -> screening as configured is harmful; ext LPEC untested
  without it.  Launched: KXn (ext LPEC, no probe) and KL12 (--lpec 12) on 10 CPU slices.
- 01:35 (executing HANDOFF_reliability.md).  Gate L: KL12 (--lpec 12) 6/19, KXn (ext LPEC, no probe) 6/19 vs K03 7 on the
  same seeds -> L1, L2 falsified at this size.  KL12: 57 LPEC rounds / 19 runs, 12 accepted (most runs stop LPEC early).
  KXn: release branches chosen in 22 rounds, 7 of them accepted; still 6 solves; all 12 solves of both arms via LPEC
  rounds.  E-L3 (LPEC_STALL=1, in-ladder LPEC) and E-L4 (LPEC_PROBE=400, LPEC_PROBE_MODE=rate) implemented + smoke-tested
  (rate smoke: s9 solved), launched as KLS / KSR.  New task variants certified (witness <= 0.0002, rest drift 0.1 mm):
  GripperCapsuleLift, GripperCubeLiftAligned, GripperCubeLift60, GripperCubeLiftRest.  SELECT=cost (return the solved
  plan with the lowest true trajectory cost) implemented + smoke (s4 solved, key 0.0086).  Early: capsule B0 1/4 (cube B0
  0/20), CK03 2/5.  Drawer closure-term rerun: X03 s3 solved (0.001) -> drawer 2 solves so far.
- 01:45 final LPEC arms (s0-19): KL12 6/20, KXn 6/20, KX 3/20, HOMX 3/20, KS 2/20 (K03 7/20).  F2f 0/12, F2h 0/8 (near misses s12 0.159, s14 0.126; ~1-2 h per CPU solve).
- 02:45 GEOMETRY (E-G1/G2): GripperCapsuleLift (upright capsule, same seeds/start/cost/contacts) CB0 (no term) 6/20 (cube
  0/20), CK03 (closure w 0.3) 13/20 (cube 7/20) -> G1 HOLDS (+6).  Capsule misses: CB0 B 11/14; CK03 A 3, B 1, D 3 (cube
  K03 B 4/13; B = 51% of cube misses overall): with the term the "touches, never opposed" class nearly vanishes on a round
  object.  Capsule CK03 solves: 9/13 no drop, 7/13 held >= 90% of lifted steps (cube 6/14, 2/14); wrist reversals median
  7, peak speed median 0.81 m/s (unchanged).  CB0 solves: 6/6 no drop, reversals median 1, held median 0.75.
  AK03 (yaw-aligned cube) 6/16 = K03 same seeds -> G2 holds (yaw not the bottleneck).  LK03 (H70) 6/16 = K03 -> T1 not
  supported so far.  KR5 (x5 terminal at-rest weight) 7/18 = K03.  Wave 2 early: KJ1 (SMOOTH_JV 1 during discovery)
  4/5, KJ03 3/5 (K03 2/5 on those seeds); KSEL, KLS, KSR 1/5 each.  RS10 (refine with SELECT=cost, SMOOTH_JV/SEL_JV 10):
  14/14 solved; returned plans drops 1.43 -> 0.93, held>=90% 2 -> 5, reversals 7 -> 5, peak speed 0.81 -> 0.70; no
  plan meets the 0.4 m/s speed bar.  Launched: E-G3 on the cube (K03A2 true normals tier A2 g 1; K03W wrench
  directions) and the capsule confirmation CK03c on seeds 20-39.
- 04:35 read-out (HANDOFF_reliability.md gates; paired = same seeds as K03 s0-19, K03 solved {2,4,7,9,11,12,19}).
  * Gate R: KJ1 (K03 + SMOOTH_JV 1, SMOOTH_OV 10, VMAX 0.3 during discovery) 13/18 so far (paired 11/16 vs K03 6/16;
    discordant 7 gained {1,3,5,8,10,13,16} vs 2 lost {7,11}; exact sign test p~0.18).  KJ03 (JV 0.3) 6/14 = K03 (4 gained,
    4 lost).  KSEL 6/18, KSR 6/18, KLS 7/18 (all ~ K03; selection by cost does not move the solve rate, as designed).
    KJ1 solves (13, juggle_stats): vmax <= 0.41 in 7/13 (K03 family ~0.8), no drop 6/13, held >= 90% 3/13, wrist
    reversals median 5 (min 3) -> 0 "reliable" by the 2-reversal bar; the speed half of R is mostly met.
  * Gate G: capsule confirmation CK03c seeds 20-39 12/20 (seeds 0-19 13/20) -> G1 CONFIRMED.  E-G3 on the cube:
    K03W (wrench directions) 7/17 = K03 7/17 on the same seeds but a different solved set (5 gained, 5 lost);
    K03A2 (tier A2, true normals, g 1) 0/19 (every run ends ~0.55-0.64, never lifted) -> negative; looks like the A2
    normals are not pulling the pads in at all (not debugged).
  * T: L60K03 (H60) 3/16 vs K03 6/16 -> longer horizon does not help (with LK03 H70 6/16).  KR5 final 7/20.
  * Launched 04:38: confirmation on seeds 20-39 (KJ1c, K03c paired), J1 (smoothness only, NO closure, s0-19: is the
    gain from the smoothness term alone?), CKJ1 (capsule + KJ1, s0-19); old-example gate O on 2 H200s: OSJ1 (smooth
    only) and OCJ1 (closure + smooth), vgate set (V14 flags, via plfv.py) + AllegroPen s0 x2 + AllegroCube s0-1.
  * K03A2 mechanism (scripts/chk_a2.py, GripperCubeLift s0 start state): all four pads' nearest object points (MJX pair
    contact) are the SAME cube corner (0.042, 0.056, 0.050), so with g = 1 every pad's push direction points at that
    corner -- the far field sees no opposition at all until a pad crosses into another face's Voronoi region (a plateau
    with a sharper, corner-attracting gradient: |grad| 1.86 -> 3.80).  The COM blob (g = 0) averages this away.  So
    "geometry-aware" normals hurt discovery; true normals only make sense at contact (anneal g with sigma if ever needed).
  * Added KJ3 (SMOOTH_JV 3, dose) s0-19 and KJ1v (JV 1, no object-speed hinge, ablation) s0-15 on the freed wave-2 slices.
- 05:45 read-out.  Smoothness during discovery is the first lever that clearly moves the cube solve rate:
  * KJ1 (closure w 0.3 + SMOOTH_JV 1, OV 10) s0-19 FINAL 15/20 vs K03 7/20 (same seeds); CONFIRMATION s20-39
    KJ1c 15/19 vs K03c 8/19 (paired 14/18 vs 8/18).  Pooled 30/39 vs 15/39.
  * Ablation KJ1v (JV 1 only, no object-speed hinge) 11/15 vs K03 5/15 -> the joint-velocity term is the active part.
  * Dose (s0-19): JV 0.3 8/17, JV 1 15/20, JV 3 10/17.
  * J1 (smoothness only, NO closure) 1/12 vs B0 0/12 -> smoothness alone does not discover; it multiplies closure.
  * Capsule + KJ1 (CKJ1) 18/18 (vs CK03 12/18 same seeds).
  * Mechanism (rows): KJ1 solves still come out of LPEC rounds (11/13), like K03.
  * Reliability (juggle_stats, solved plans; "reliable" = no drop, held >= 90% while lifted, vmax <= 0.4, <= 2 wrist
    reversals): CK03 0/13, KJ1 0/15 (vmax median 0.55, 5 reversals), KJ1v 0/8, KJ3 3/10 (9/10 no drop, median 1
    reversal, held 0.96), CKJ1 2/16 (13/16 no drop, median 3 reversals).  JV 3 = steadier but fewer solves -> launched
    P3KJ1: polish the 15 KJ1 solves with SMOOTH_JV 3 + SELECT=cost (no closure).
  * OLD-EXAMPLE GATE (first pass, vgate set + pen + AllegroCube via plfv.py, V14 flags): FAILS for SMOOTH_JV 1 as an
    absolute weight: PushSphere2d 0/10, PushMultiSphere2d 0/6, PushSphere2dHard 5/10 (plans stall far from goal);
    FingersSphere2dRandomized 24/24, AllegroBallTableHard 10/10, PushBox2d 6/6, Knob 20/20, AllegroCube 2/2 (both arms).
    Pen and FingersHardLong crashed (Gurobi size-limited license: I had not sourced pace_env.sh) -> rerunning.
    Cause: the weight is not scale-free -- max diag(Q) is 100 on the cube and AllegroPen, 1 on PushSphere2d/Multi, 5 on
    PushBox2d/Fingers, so JV 1 is 1% of the cube's error scale and 100% of PushSphere2d's.  Added SMOOTH_KAPPA
    (smooth_patch.py: wj = kappa * max diag(task.Q); kappa 0.01 = KJ1v exactly on the cube) and launched the full gate
    with kappa 0.01 (OSK1), plus a no-term control through plfv.py (ONS0) and JV 0.1/0.3 probes on the push tasks.
  * Launched CJK: capsule + SMOOTH_KAPPA 0.01, NO closure (a run with no grasp-related cost at all), s0-19.
- 07:10 read-out.
  * GATE O PASSES for the scale-free form: OSK1 (SMOOTH_KAPPA 0.01, no closure; vgate set + knob, V14 flags, via
    plfv.py with pace_env.sh): FingersHardLong 24/24, Fingers 24/24, PushSphere2d 10/10, PushSphere2dHard 10/10,
    AllegroBallTableHard 10/10, PushMultiSphere2d 6/6, PushBox2d 6/6, Knob 20/20 (= 90/90 + 20/20), AllegroPen s0 2/2,
    AllegroCube s0-1 2/2.  Control through the same launcher with no term (ONS0): push tasks 26/26.  Absolute weights
    on the push tasks: JV 0.1 -> PushSphere2d 7/10; JV 0.3 -> 0/10, Multi 0/6, Hard 9/10 (so the push tasks tolerate
    ~1% of their error scale, the same kappa that helps the cube).  Absolute JV 1 with license: pen 2/2, FingersHardLong
    23/24.  CLOSURE + JV 1 (OCJ1): pen 0/2 (the closure term acts on the free pen object), FingersHardLong 21/24 ->
    the closure term must stay out of always-on defaults (hand-off/discovery-only at most).
  * CJK (capsule, SMOOTH_KAPPA 0.01, NO closure -- no grasp-related cost): 14/20 vs CB0 6/20 (same seeds).  Cube analog
    (J1, no closure) 1/20.  CKJ1 (capsule closure + KJ1) final 20/20.  KJ1c final 16/20 vs K03c 9/20; KJ3 12/20; KJ03 10/20.
  * P3KJ1 (polish the 15 KJ1 solves at JV 3 + SELECT=cost, no closure): 15/15 stay solved; vmax <= 0.4 in 9/15 (KJ1
    6/15), no drop 7/15 (5/15), reversals median 3 (5); 1 fully reliable.
  * Steadiness (juggle_0715.jsonl): the closure term itself causes the juggling.  Without it (CB0, CJK) median wrist
    reversals 1 and CJK holds 100% of lifted time (median), 13/14 no drop; with it (CK03, CK03c) median 7.  KJ3 (cube,
    closure + JV 3): 11/12 no drop, median 1 reversal, held 0.96, 3/12 fully reliable; CKJ1 3/20.  Nothing passes the
    0.4 m/s bar often (CJK median 0.61): the plans lift 8 cm in about 1 s.
  * Launched CJKc: capsule + kappa 0.01, no closure, seeds 20-39 (confirmation of the no-shaping capsule result).
- 08:25 final.  CJKc (capsule, SMOOTH_KAPPA 0.01, NO closure) s20-39 14/20 vs CB0c (no term) 5/20; every CB0c solve is
  also a CJKc solve.  Pooled s0-39: smoothness only 28/40 vs no term 11/40 on the capsule (cube: smoothness only 1/20).
  All allocations released or expired; rows in results/closure/rows_snap.jsonl, plans in results/node_archives,
  steadiness in results/closure/juggle_0715.jsonl, GIFs (gallery v3) in results/closure/gifs.
