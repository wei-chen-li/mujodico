# HANDOFF: geometry that scales — a sampled-surface POP and a global-geometry front end for LMS-IPPAS (2026-12-01)

Status: **plan only. Nothing in this document has been implemented or run.** Every expectation is reasoning from
earlier results or from reading code. Numbers marked "estimate" are mine and unmeasured. Numbers marked "known" are
from `NOTES.md` in this folder (state at 15:00 on 2026-12-01).

Folder: `mujodico/docs/handoff_2026-12-01_pop/`. New code goes in `scripts/geo/`, new results in `results/geo/`, the run
log in a new `NOTES_geo.md`.

**Another session was editing this folder while this plan was written (15:10-15:30):** `scripts/pop_models.py` gained a
3D model `grip3d`, and `scripts/hp8_*`, `scripts/two_sphere.sh`, `results/hp8/`, `results/e2/ts*` appeared. None of it
is in `NOTES.md` yet. Read `NOTES.md` again before starting, do not edit `pop_models.py`, `pop_round.py` or `NOTES.md`
(import and wrap them, as `pop_models_pusht.py` does), and take any `grip3d` cost numbers from that session's log.

Read first: `NOTES.md` (the R2P run log) and `HANDOFF_relax_round.md` (the R2P plan; its vocabulary `ABS`, `REL`, `RND`,
`MFX`, `XFER`, `POL`, P0 / P1 / P2 is used here unchanged).

## 0. Summary

**Problem.** R2P (relax, round, polish) solves grasp tasks the backbone cannot: Aligned cube lift 19/20 (13 robust at
dt/2) against 3/20 (0), yawed cube lift 36/40 (9 robust) against 4-8/40 (0), honest judge. But every model so far is a
hand-written polynomial description of one object, and its cost grows with the number of faces, free-space cells and
robot contact points. The user's concern: this will not scale to unwieldy geometry, many objects, or contact with any
part of the robot. LMS-IPPAS needs only local geometry queries, but lacks the global information that made R2P work.

**Reading of the evidence** (section 1). The moment relaxation was shown to matter for one decision: which surface
regions carry force, and with what wrench. Timing, approach, free-space routing and legality came from the sampler,
the mode-fixed solve and the polish. Global cues placed inside the lifted IP failed five times.

**Two schemes, one pipeline.** Both replace the hand-written model by a list of surface patches sampled from the
MuJoCo model, and both end in the existing sampler and polish. They differ in the stage that produces the mode prior.

| | Plan A: POP-S (scalable POP) | Plan B: G-LMS (global geometry for LMS-IPPAS) |
|---|---|---|
| prior over contact modes | order-2 moment relaxation on a generated, reduced model | a linear program that allocates the required object wrench to patches |
| geometry enters as | patch list -> generated polynomial rows | patch list -> wrench matrices and cones (numbers only) |
| cost driver | clique size (modes per contact) and one build per task | number of patches x knots (linear) |
| object path | free (decided by the relaxation) | nominal, later re-linearized |
| expected limit | 3D + many contacts may still be heavy | tasks where the object must detour (pivot, slide to an edge, regrasp) |

**What decides** (section 4, E1 and E9). One experiment swaps only the prior in today's pipeline: uniform (known 0/20
lifts), wrench LP (new), order-2 moments (known 20/20). If the LP is within noise of the moments on the grasp family,
Plan B is the scalable line and the POP is kept for object-detour tasks. If the LP is near uniform, the second-order
moments are doing real work and the effort goes into Plan A.

**Order of work.** E0 (three cheap probes on the existing M1a model) and E1 (prior swap) first; both need no new
polynomial model. Then the patch generator (E2-E3), the generic hand-off (E4), new shapes (E5), contact anywhere on
the robot (E6), the stall-triggered use inside PLF-V (E7), 3D / Allegro / two objects (E8), scorecard (E9).

## 1. Evidence the design rests on

### 1.1 What the relaxation contributed, and what it did not

| finding (known, `NOTES.md`) | implication |
|---|---|
| Uniform mode prior: 0/20 seeds with a lift plan, with the repair sampler (0 feasible of 376) and with the Markov sampler; moments prior: 20/20 | a global prior over contact faces is necessary; the legality graph alone is not enough |
| Moments "encode the pinch, not its timing": left pad on +y face 0.45-0.6, right pad on -y face ~0.4, opposed squeeze ~0.5 N with ~mg/2 vertical each, cube at goal height by step 2-3 | what the relaxation supplies is wrench-level face selection; a force-allocation problem has the same content |
| Push-T, free cells added to the relaxation (9 -> 14 modes): build 72 -> 711 s, solve 15 -> 67 s per seed (contended); P0 6 -> 12 of 30, but P1 26/30 and P2 30/30 with either model | free-space geometry inside the relaxation does not buy final solves |
| Rounded cost stable from 20 IPM iterations; bound gap 22-100% | only coarse moments are used |
| Plain rounding 0/20; + adjacency repair and per-pad delays 20/20; Markov sampler 47-51% feasible | timing and legality come from the mode-adjacency graph in the sampler |
| P0 (no polish) 18/20 on Aligned; witness plans 4/4 robust; cube lift solved from a pre-grasp 2/2 (2026-11-24) | LFDDP / PLF-V is a sufficient local solver once the joint contact choice is right |
| Polish adds solves (27 -> 36 of 40) but not robustness (10 -> 9) | robustness is outside the scope of both plans; track it, do not expect to move it |

### 1.2 Where the cost comes from

- The order-2 block of a clique with n variables has (n+1)(n+2)/2 rows: push-T 12 variables -> 91; M1a 15 -> 136;
  M1b 17 -> 171. Each face or free cell adds one mode variable per robot contact point in the same clique.
- `grip3d` (written by the concurrent session, cost unknown to me) has 9 modes per pad and 43 variables per stage
  (state 8, inputs 27, next state 8). As a single clique that is a block of 990 (estimate from the formula).
- The sieve + facial path is unusable beyond toy sizes (> 30 min, 61 GB GPU); only the x0-pinned path
  (`pop_mroot.py`, `ipm_mpc.MPCSolver`) is practical. Its build is per model structure, 72-711 s, and is reused across
  seeds only because the seed enters `x0` alone.
- Hand work per task so far: the face list, inflation by the pad radius, concave-corner shrinkage, convex free cells,
  knot sets for the adjacency LP, the pinch-plane reduction, and a task-specific `XFER` (`xfer_grip.py`,
  `xfer_pusht.py`).

### 1.3 Global geometry inside the lifted IP: negatives not to repeat

| attempt | result |
|---|---|
| per-face far-field force candidates (`face_ff.py`, `pfilqr.py`) | cube 0/9 hand-offs (pads gather on one face); push-T 0-3/6 (first-order value dominated by yaw) |
| contact-location lifting, E0 probe | 0 of 61 rows pass; an opposed pair cancels at first order; location value gated by motion |
| FRIC (extra lifted variable) | hurts even at rho ~ 0 (changes the IP path) |
| shape rounding (inner / outer cylinder) | discovers a straddle, plans knock the true cube |
| free or ghost object forces | relaxed problem reaches the goal 24/24, exact problem 2/24 |
| closure cost | 7/20 (15/20 with joint smoothness) under the base law, juggles; the user finds it too prescriptive |

Consequence for Plan B: global geometry reaches LMS-IPPAS as a jointly chosen **starting point** (initial controls),
never as extra variables, forces or cost terms in the exploration IP.

## 2. Methods

### 2.0 Terms

| term | meaning |
|---|---|
| patch | a small planar piece of an object's surface: centre, outward normal, two tangent directions with extents, all in the object's body frame |
| patch list | all patches of one object, with an accessibility flag per patch and a table of surface distances between patches |
| slot | one robot part that can carry a contact force (a pad, a fingertip, or a whole link) |
| mode | per slot and step: "in contact with patch j" or "free" |
| prior | array P[k, slot, mode] of mode probabilities handed to the sampler (today: first moments of the relaxation) |
| oracle | whatever produces the prior: uniform, wrench LP, or moment relaxation |

### 2.1 Pipeline

```
MuJoCo model + x0 + goal + Q, Qf, R
  -> PATCH   patch list per object                      [mujodico venv, once per task]
  -> ORACLE  prior over modes                           Plan A: generated POP + REL    [tap venv, GPU, build once]
                                                        Plan B: wrench LP              [CPU, per seed]
  -> RND     Markov sampler on the patch adjacency graph (pop_round.py --sampler markov, unchanged)
  -> MFX     Plan A: mode-fixed NLP in the generated model (casadi IPOPT, unchanged)
             Plan B: mode-fixed wrench LP (feasibility + forces)
  -> KSEED   kinematic seed: robot path and servo targets from (object path, slot -> patch assignment, forces)
  -> POL     P0 rollout, then LFDDP / PLF-V with --from-us, true-law judge selects    [unchanged]
```

`PATCH`, `RND`, `KSEED`, `POL` are shared. The two repos stay separate processes exchanging `.npz` files.

### 2.2 `PATCH`: the patch list (shared)

Built from the MuJoCo model with the mujodico venv (the tap venv has no `mujoco`), saved as one `.npz` per object.

1. **Sampling.** Box: one patch per face (exact), optionally subdivided on a grid. Sphere, capsule, cylinder:
   patches at sampled surface points with the tangent plane and an extent set by a chord-error bound (default 1 mm).
   Mesh: faces of the convex pieces MuJoCo already uses for collision, merged by normal (angle tolerance) and area.
2. **Inflation.** Each patch is offset outward by the radius of the robot geom that will touch it (as M1a inflates the
   cube by the pad radius). Slots with different radii get their own offset.
3. **Accessibility.** A patch is accessible at an object pose if a sphere of the slot radius placed on it clears the
   environment (MuJoCo distance query). The bottom face of a resting cube is inaccessible; it becomes accessible when
   the object is lifted or overhangs. Stored as a function of the object pose, evaluated along the path the oracle uses.
4. **Adjacency.** Surface distance between patch centres around the inflated object (shortest path on the patch
   graph). The sampler needs: which patch may follow which, and how many free steps the transit takes at the speed
   bound `dmax` (0.03 m per abstract step, known to be the right bound for the gripper).
5. **Hierarchy.** Each patch records its parent in a coarser list (box face -> grid cell), for coarse-to-fine.

Check before anything is built on it: the patch list of the 5 cm cube reproduces M1a's three faces, `Hc`, the face
bounds and `pinch_knot_sets()` to 1e-12.

### 2.3 Plan A: POP-S

Four changes to the model class, each a flag in a generator `pop_gen.py`, each tested alone against today's M1a.

- **A1. Generated rows.** `pad_rows` in `pop_models.py` already loops over a face list `(normal, tangent)`. The
  generator builds the same rows from a patch list: contact with patch j = on its plane at both ends of the step,
  inside its extents, stick, force in its cone; plus one-hot rows. New geometry is data, not a new model. `meta`
  carries `groups`, `modes`, `knot_sets`, `pad_points` so `pop_round.py` runs unchanged.
- **A2. No free cells in the relaxation.** `REL` sees one free mode per slot (force zero, position unconstrained).
  The sampler and `MFX` use the full model with free cells; the free mass of the prior is split evenly over the
  cells admissible at that step. Transit time is enforced by the sampler through the adjacency table.
  Motivation: push-T, 5 extra modes cost ~10x build and ~4x solve and changed no final count.
- **A3. Object-frame split cover.** Contact point and force of each slot are written in the object frame (M1b already
  does this). Then a slot's rows involve only its own point at k and k+1, its force and its modes: no object pose and
  no other slot. Pass an explicit clique list to `MPCSolver(o, opts, cover=<list>)`:
  leaf_i = {a_i,k, a_i,k+1, f_i, lam_i}; hub = {object pose at k and k+1, all f_i, support forces, robot base};
  link_i = {object pose, a_i, robot base} for the kinematic rows. Leaf size grows with the patches of one slot only;
  hub size does not grow with patches at all.
  Known risk (docstring of `clique.py:build_clique_structure`): an unmerged cover left cross moments unpinned on the
  quadrotor (near-null tail, 2-4x slower). E0-b measures this on M1a with existing flags before any model is rewritten.
- **A4. Coarse to fine, per task.** Solve on the coarse list for a few pilot seeds, pool the marginals, split only the
  patches whose pooled marginal exceeds a threshold (default 0.15), keep the others as single coarse modes, build once
  more. Per-seed refinement is not possible in the relaxation: every structure change costs a build of minutes.
- **A5. Contact anywhere on the robot.** One slot per robot link, not per point. The link enters the model as a reach
  set: the region of the base frame its surface can touch, fitted from sampled forward kinematics as an ellipsoid or
  box (degree-2 rows; rule 5 of `HANDOFF_relax_round.md`, planned for Allegro and never run). Where on the link the
  contact lands is decided by `KSEED` against the link's own collision geometry.

Many objects: one hub per object, joined by a clique for each object pair that may touch (both poses + the contact
force). Slots are shared: a slot's one-hot runs over the patches of all objects. Untested; E8.

### 2.4 Plan B: G-LMS

LMS-IPPAS / PLF-V stays the solver, cost unchanged. The oracle is a linear program on the patch list.

**B1. Wrench LP on a nominal object path.** Inputs: patch list; slots i = 1..P; a nominal object path xbar_k,
k = 0..N (interpolation from the start pose to the goal pose); the wrench w_req,k the contacts must supply along it
(quasi-static: minus gravity and support; viscous joints as in the push tasks: damping x path velocity).

- Variables per step k: force f_ijk of slot i on patch j, written as normal and tangential components in the patch
  frame; activity a_ijk in [0, 1]; support forces s_mk at the object's support points; slack wrench e_k.
- Rows: pyramidal cone with mu / (1 + margin) (as MuJoCo and as the POP models); normal force <= fmax a_ijk;
  sum_j a_ijk <= 1 per slot; a_ijk = 0 on inaccessible patches; support forces in their cone and only at steps where
  the nominal path rests on the support; balance sum_ij G_j f_ijk + sum_m G_m s_mk + gravity + e_k = w_req,k with
  G_j = [I; c_j x] constant in the body frame; pairwise exclusions the robot imposes (two jaws cannot swap sides)
  as a_ijk + a_i'j'k <= 1.
- Objective: rho_e |e_k|_1 + sum of activities + gamma sum |a_ij,k+1 - a_ijk| (switching) + the task's R applied to the
  distance from each slot's start to the patch (the transcription of the control cost, used as a tie-break).
- Output, in the file format `pop_round.py` already reads (`X_round`, `U_round`): mode columns = activities, free =
  1 - sum_j a_ijk; force columns = LP forces; states = nominal path. No change to `pop_round.py` is needed.
- Size: patches x slots x steps x 4. For 48 x 2 x 15 that is 5760 variables; `scipy.optimize.linprog` (HiGHS) or
  `clarabel`, both in the tap venv. Under a second per seed (estimate). No build, so per-seed refinement is free.

The first-order failure of the earlier in-solver attempts does not apply: the LP cannot balance a lift with one pad,
so opposition is forced by the balance row, not discovered by a gradient.

**B2. Free object path (only if B1 fails on a family, see HB2).** Make the object path a variable: linearize the
object's quasi-static or viscous law about the current path, add the task's Q on the object, solve a QP, re-linearize
2-3 times. The first path is the nominal one; later paths can come from the PLF-V incumbent.

**B3. Mode-fixed LP.** For a sampled mode sequence, fix the activity pattern and re-solve B1: infeasible sequences are
rejected in milliseconds, feasible ones return forces. This is Plan B's `MFX`.

**B4. Stall-triggered use.** Inside PLF-V, call PATCH -> LP -> RND -> KSEED from the incumbent's true state for the
remaining horizon when the solver ends short of the goal, in the place of an LPEC round (`run_round(U_from, lpec_round)`
in `lfddp_v_dump_rp.py`). Tasks that solve today never call it. Needs the user's approval (section 9, item 3).

### 2.5 `KSEED`: generic hand-off (shared; replaces `xfer_grip.py` / `xfer_pusht.py`)

Inputs: MuJoCo task, object path, slot -> (patch or free) per step, contact forces.

1. **Robot path.** Batched damped least squares on the robot configuration q_k (MJX, all samples of a seed at once).
   Residuals: for a slot assigned to patch j, the signed distance between the slot's geom and the patch centre (at
   the object pose of that step) and the alignment of the contact normal with the patch normal; for a free slot,
   clearance to the object and environment; joint limits; per-step joint displacement bound. Only MuJoCo's own
   distance functions are used, so any link and any object geometry works.
2. **Controls.** Position servos: target = q_k+1 + J_i^T f_i / kp per actuator (generalizes "jaw target = opening
   minus fn / kp"). Velocity servos: (q_k+1 - q_k) / dt + J_i^T f_i / kv (the push-T convention).
3. **Object-relative tracking (option).** During the P0 rollout, recompute the target from the simulated object pose
   with one least-squares step per time step. Generalizes the body-frame tracking that took push-T P0 from goal
   errors 1-2.4 to 0.03-0.12.
4. Output `us[H, nu]` (`.npz`, key `us`) for `--from-us`, plus the P0 rollout under the stated judge and at dt/2.

### 2.6 Open design decisions

| id | decision | default | settled by |
|---|---|---|---|
| D-patch | patches per object and chord error | box: faces; curved: 1 mm chord; cap 48 | E3, E5 |
| D-free | free cells in `REL` | merged (A2) | E0-c |
| D-cover | clique cover | `auto`; then explicit split (A3) | E0-b, E3 |
| D-path | nominal path in B1 | straight interpolation over all N steps | E1; B2 if HB2 fails |
| D-tv | switching weight gamma in B1 | 0.1 (the sampler's switch prior) | E1 sweep {0, 0.1, 1} |
| D-slot | slot = point or link | point for pads / fingertips, link otherwise | E6 |
| D-track | `KSEED` open loop or object-relative | open loop for lifts, relative for pushes | E4 |
| D-trig | when B4 fires | PLF-V "exhausted" short of the goal, once | E7 |

## 3. Hypotheses

Noise rule throughout: 2 of 20 and 3 of 40 are not differences.

| id | hypothesis | pass | fail means |
|---|---|---|---|
| HC1 | Smaller cliques keep the marginals informative | M1a with `--cover raw` or `supp`: LIFT-HELD >= 18/20 and Markov feasible fraction >= 35% (known with `auto`: 20/20, 47-51%), solve time not above `auto` | A3 is not free -> FA-1 |
| HF1 | Free cells are not needed in the relaxation | M1a with one free mode in `REL`: LIFT-HELD >= 18/20, P0 on Aligned >= 16/20 (known 18/20), smaller block and shorter build | keep cells in `REL` for approach-critical tasks; A2 off by default |
| HB1 | A wrench LP gives a prior as good as the moments on the grasp family | Aligned s0-19: LIFT-HELD >= 18/20 and P0 >= 16/20 (>= 10 robust); CubeLift s40-79: P0 >= 24/40 (known moments: 18/20 (12), 27/40 (10)) | the second-order moments matter -> FB-1; Plan A is the main line |
| HB2 | The fixed nominal path is enough for lifts but not for underactuated motion | push-T v2 s0-29 with the B1 prior: P1 >= 24/30 (known moments 26/30) | expected to fail; B2 must then reach 24/30 or pushing stays with the backbone, which already solves it |
| HA1 | The generated model equals the hand-written one | generated M1a: witness violation <= 1e-7, bound within 1% on 5 seeds, LIFT-HELD 20/20 | generator bug; fix before anything else |
| HA2 | Cost grows slowly with geometric detail | planar pinch with 3 / 6 / 12 / 24 contact patches per pad: with A2 + A3 + A4 per-seed solve within 2x of the 3-patch time and LIFT-HELD unchanged; monolithic recorded for contrast | FA-2 |
| HK1 | The generic hand-off matches the hand-written ones | P0 with `KSEED` within noise of `xfer_grip.py` on Aligned (18/20) and CubeLift (27/40) and of `xfer_pusht.py` on push-T v2 (12/30) | FB-2 |
| HG1 | New shapes work with no hand-written model | GripperCapsuleLift and GripperTallBoxLift, honest judge: solved >= 2x the honest backbone on paired seeds and >= 12/20 | FA-3 (curved patches), or signature table |
| HW1 | Contact with any link is representable and found | FingersSphere2d family with link slots: plans use link contacts where the LMS plans do; fingers-rand solved >= 22/24 and fingers-hard one-shot above its one-shot baseline (6-12/24) | FW |
| HS1 | The stall-triggered oracle helps hard tasks and leaves old ones alone | old-example gate unchanged (same count as the paired rerun, median time within 5%); cube lift from scratch + B4 >= 24/40 | FB-3 |
| HT1 | The front end is cheap | Plan B: PATCH + LP + RND + KSEED <= 10 s per seed after compile; Plan A: <= 30 s per seed after one build (known R2P: 14-67 s root + 17-28 s rounding) | profile; candidate count and batching are the levers |
| HR1 | Robustness is unchanged (not a target) | robust-at-dt/2 fraction within noise of the reference arms | if it drops, the hand-off lost the squeeze: check `KSEED` force feed-forward |

## 4. Experiments

General: MuJoCo-side runs follow `../handoff_2026-11-30_speed/HANDOFF_SPEED.md` (GPU, all seeds of an arm in one
process). Honest judge (`TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap`) for gripper and Allegro, base law for the old 2D
tasks. Paired seeds, same node for paired arms. Reference arms are rerun, not quoted, whenever the node or the code
changed. Log every run in `NOTES_geo.md`.

### E0. Three probes on the existing M1a (no new model) — first

- E0-a. **Freeze the references.** Rerun on the node to be used: Markov K 32 / top 8 P0 on Aligned s0-19 (known 18/20,
  12 robust) and on CubeLift s40-79 with the rotated pinch plane (known 27/40, 10 robust). Record the front-end times.
  Read the concurrent session's results for `grip3d` and the two-sphere variant and note them.
- E0-b. **Cover probe.** `pop_mroot.py --model pinch_lift --N 15 --kw '{"dmax": 0.03}' --seeds 0-19 --cover raw` and
  `--cover supp` (both exist in `ipm_mpc.pin_cover_by_name`). Record clique sizes (`m_max`), build, per-seed solve,
  status. Then the standard rounding (`--sampler markov --K 32 --top 8`). Tests HC1.
- E0-c. **Merged free mode.** A wrapper model (new file, `pop_models.py` untouched) with 3 contact modes + 1 free mode
  per pad for `REL`; map its first moments to the 6-mode prior (free mass split over admissible cells); round with the
  unchanged 6-mode M1a. Tests HF1.

Outcome rule: HC1 and HF1 both pass -> A2 and A3 are defaults for every generated model. One fails -> that flag is
off by default and Plan A's size estimate is revised before E3. Neither result blocks E1.

### E1. Prior swap: the oracle ladder — the shared decision experiment

Write `wrench_lp.py` (B1 for the planar pinch: slots L and R, patches = the three faces, support = table) and have
it write `_round.npz` files. Everything downstream is today's pipeline: `pop_round.py --sampler markov --K 32 --top 8`,
`xfer_grip.py`, P0, dt/2 check, and the proximal polish arm for the best prior.

| prior | Aligned: LIFT-HELD / P0 (robust) | CubeLift s40-79: P0 (robust) | front end s/seed |
|---|---|---|---|
| uniform | 0/20 / - (known) | - | |
| wrench LP, gamma 0 | | | |
| wrench LP, gamma 0.1 | | | |
| wrench LP without the pairwise exclusion | | | |
| moments, `--cover raw` (from E0-b) | | | |
| moments, `auto` | 20/20 / 18/20 (12) (known) | 27/40 (10) (known) | |

Also record the Markov feasible fraction and, for three seeds, the priors side by side (LP against moments).
Second family: push-T v2 s0-29 with a B1 prior (viscous required wrench along the nominal path; free cells as in the
existing model), compared at P0 / P1 / P2 with the known 12 / 26 / 30. Tests HB1, HB2.

Outcome rule:
- HB1 passes -> Plan B is the main line for grasp-type tasks; go to E2 (patch generator) and E4 (`KSEED`), and build
  Plan A only as far as E3 needs for the comparison.
- HB1 fails with the LP clearly above uniform -> FB-1 (LP as a patch pruner for the relaxation, or tighten the LP).
- HB1 fails at the uniform level -> stop Plan B at this point; Plan A is the line; record what the moments have that
  the LP lacks (compare the priors of the three inspected seeds).
- HB2 as expected (B1 fails on push-T) -> run B2 on push-T once; if it also fails, pushing stays with the backbone.

### E2. Patch generator and generated model (HA1)

1. `patches.py`: box, sphere, capsule, cylinder, mesh; inflation; accessibility; adjacency; hierarchy. Check of
   section 2.2 on the cube.
2. `pop_gen.py`: generated planar pinch model from the cube's patch list with flags A1-A3. Witness check, bound and
   LIFT-HELD against M1a. Tests HA1.
3. `wrench_lp.py` reading the patch list instead of hard-coded faces; must reproduce E1's LP rows exactly.

### E3. Growth with geometric detail (HA2)

Planar pinch, cube faces subdivided to 3 / 6 / 12 / 24 contact patches per pad. Arms: monolithic (`auto` cover, free
cells in), A2, A2 + A3, A2 + A3 + A4 (refinement pattern from 5 pilot seeds), and the wrench LP. Record per arm and
size: largest block, build time, per-seed time, peak memory, LIFT-HELD, Markov feasible fraction. Stop an arm when
its build passes 30 min. This table is the scalability claim; it is reported whether or not it is favourable.

### E4. Generic hand-off (HK1)

`kseed.py` on three tasks where a hand-written `XFER` exists: GripperCubeLiftAligned, GripperCubeLift (yawed: `KSEED`
must find the wrist yaw itself; no pinch-plane rotation), PushT2dHard (velocity servo, object-relative tracking).
Same plans in, P0 and dt/2 out. Tests HK1. If P0 is below the hand-written `XFER`, classify the misses with section 5
before changing anything.

### E5. New shapes, no hand-written model (HG1)

GripperCapsuleLift (curved) and GripperTallBoxLift, both in `bench_tasks.py`, then one non-convex object (a T- or
L-shaped block; needs a new task class, with its own `__init__`, see the registration pitfall in the PACE notes).
First the honest backbone on each (not measured for these under the honest judge). Then Plan B end to end, and Plan A
if E1 kept it alive. Classify plans (LIFT-HELD / ONE-SIDED / NONE) before counting solves.

### E6. Contact anywhere on the robot (HW1)

FingersSphere2d (`examples/tasks/fingers_sphere_2d.py`: four capsule links of radius 0.03, sphere 0.08, velocity
servos, friction 0.2) and the fingers-rand / fingers-hard variants; base law (old 2D family).
Slots = the four links. Patch list = arcs of the circle. Required wrench from the joint damping (1 and 0.025) along
the nominal rotation. Reach set per link from sampled joint angles. `KSEED` decides where on each capsule the contact
is. Report: solved, which links the plans use against the LMS plans, and whether sampled sequences contain regrasps on
fingers-hard. Baselines: fingers 23/24 one-shot, fingers-hard 6-12/24 one-shot (rerun both).

### E7. Stall-triggered oracle inside PLF-V (HS1) — needs approval (section 9, item 3)

Wrapper in the style of `plfv_r2p.py` (process-local, no package edit): when a PLF-V round ends short of the goal,
build the oracle problem from the incumbent's true state and remaining horizon, sample, `KSEED`, select by the
true-law judge, continue from the best. Runs: old-example gate (paired, with and without the wrapper), cube lift from
scratch s40-79, Aligned s0-19.

### E8. 3D, Allegro, two objects (gated on E1-E5)

1. 3D gripper: the generated 3D model against the concurrent session's `grip3d`, and Plan B in 3D (LP is dimension
   agnostic; `KSEED` already is). GripperCubeLift s40-79 without the pinch-plane stand-in.
2. Allegro bar `AllegroBBarLift20H` (honest baseline 3/20): fingertip slots first, then link slots; reach sets. Check
   that seeds place the wrist within thumb reach (the 2026-11-27 failure).
3. Two objects: elevated placement / stack. Expected: Plan B's fixed path fails where the object must be carried
   rather than pushed only if the path is wrong, so run B1 with the straight path (which is a carry) and compare with
   the push basin the backbone falls into. Plan A with two hubs if the build fits.

### E9. Scorecard and verdict

One table, paired seeds, judge stated per row; arms: backbone, hand-written R2P (today's best), Plan A, Plan B,
Plan B stall-triggered. Columns: solved, robust at dt/2, median front-end time, median total time, model hand work
(lines of task-specific code).

Tasks: GripperCubeLiftAligned s0-19, GripperCubeLift s40-79, GripperCapsuleLift s0-19, GripperTallBoxLift s0-19,
non-convex lift s0-19, Allegro bar s0-19, PushT2dHard s0-29, fingers-hard s0-23, old-example gate.

Verdict:
- **Plan B useful:** HB1 and HK1 pass, HG1 passes on two new shapes, the gate is unchanged, front end <= 10 s per seed.
- **Plan A useful:** HA1 and HA2 pass and Plan A beats Plan B by more than noise on at least one family.
- **Both restricted:** only the box-like grasp family works -> keep hand-written R2P there, keep the patch generator
  and `KSEED` as tooling.
- **Neither:** generated models or seeds do not reach hand-written R2P within noise after the fallbacks.

## 5. What to change, by signature

| signature | likely cause | action |
|---|---|---|
| LP prior spreads activity evenly over a face or over symmetric faces | degenerate LP optimum | switching weight gamma, travel tie-break, pairwise exclusions; then FB-1 |
| LP prior puts contact on patches the robot cannot reach together | no robot coupling in the LP | reach-set rows per slot; pairwise exclusion table from sampled IK |
| LP infeasible without slack on many steps | nominal path not followable (underactuated) | B2 |
| Markov feasible fraction < 20% | adjacency table too permissive or too strict | check transit steps against `dmax`; inspect rejected sequences |
| split cover: IPM stalls earlier, marginals flat | cross moments unpinned | merge leaf with link clique; `merge_max` sweep; FA-1 |
| coarse pass puts no mass on a patch that the fine model needs | feature averaged out | always keep high-curvature and small-area patches at the fine level; FA-2 |
| `KSEED` least squares does not converge for an assignment | assignment kinematically impossible | reject the sample; count it; if > 50% add reach rows upstream |
| P0: slots arrive late | speed bound too loose | per-step joint bound from the measured servo speed (the `dmax` lesson) |
| P0: slots arrive, object slips | force feed-forward wrong or margin too small | check J^T f / kp sign and size on the witness; margin 0.3 |
| P0 fine at dt, fails at dt/2 | known fragility, not specific to these plans | record under HR1; do not tune for it here |
| gate changes with the stall wrapper | wrapper fires on tasks that would have recovered | fire once, only after "exhausted"; FB-3 |

## 6. Fallbacks

- **FA-1. Small cliques lose the signal (HC1 fails).** Sweep `merge_max` between the raw and the merged cover; use the
  `hybrid` cover; keep the leaf split but add the object pose to each leaf (larger, still independent of other slots).
  If only the fully merged cover works, Plan A's lever is the mode count alone (A2, A4).
- **FA-2. Coarse to fine is not enough (HA2 fails).** Use the wrench LP as a per-seed pruner: the LP on the fine list
  marks the patches that can contribute, and the relaxation is built once on a fixed-size union of those patches over
  pilot seeds. Or cap the patch count and rely on the polish for the remainder.
- **FA-3. Planar patches are too crude for curved objects (HG1 fails on the capsule).** Quadric patches for sphere /
  capsule / cylinder in Plan A (degree-3 rows, weaker at order 2); in Plan B simply more patches (the LP is cheap).
- **FB-1. The LP prior is not informative enough (HB1 fails).** In order: (i) switching and sparsity weights;
  (ii) the mode-fixed LP as a filter on samples from a flatter prior, with K raised to 128 (cheap, B3);
  (iii) a small mixed-integer version with the path fixed (Gurobi on the mujodico side, 2 threads / 60 s);
  (iv) LP as pruner for the relaxation (FA-2); (v) the relaxation on the coarse list only, LP for refinement.
- **FB-2. `KSEED` is worse than the hand-written `XFER` (HK1 fails).** Object-relative tracking on; two or three
  passes of roll out / measure slot error / shift targets; a short kinematic warm start from the task's reference
  controls. Keep `xfer_grip.py` for the gripper results while this is fixed.
- **FB-3. The stall wrapper disturbs old tasks (HS1 fails).** Restrict it to tasks with free-joint objects; make it
  opt-in per task family; or drop B4 and use Plan B only as a front end on tasks the backbone is known to fail.
- **FW. Link slots blow up or give impossible combinations (HW1 fails).** Restrict slots to links whose reach set
  meets the object along the path; sample link assignments in `KSEED` instead of in the oracle; fall back to
  fingertip-only slots and report whole-body contact as not covered.
- **F-all. Neither plan reaches hand-written R2P.** What survives: the patch list and `KSEED` remove most hand work
  from R2P; the mode-fixed LP is a millisecond feasibility test for any proposed contact sequence; the scalability
  table of E3 states the limit of the POP honestly.

## 7. Implementation notes

### 7.1 Code facts (read 2026-12-01; verify before relying on them)

| fact | where |
|---|---|
| `MPCSolver(o, opts, cover=...)` accepts `'auto'` (merged), `'raw'` (unmerged), `'supp'` (constraint supports), `'hybrid'`, or an explicit clique list; `cliques=` also exists | `tap_sos_jax_paper/tap_sos_jax/ipm_mpc.py:33, 103` |
| Unmerged covers left unpinned cross moments on the quadrotor; every constraint support must lie in some clique or it is appended | `tap_sos_jax/clique.py:119-157` |
| `pop_mroot.py` already has `--cover` and `--max-iter`; it writes `X_round`, `U_round`, `ML`, `MM` | `scripts/pop_mroot.py` |
| The sampler's prior is `probs(o, U0)`: the mode columns of `U_round`, clipped and normalized; `--prior uniform` is the ablation. A different oracle only has to write `X_round` / `U_round` | `scripts/pop_round.py` (`probs`, `main`) |
| Markov sampler needs `meta['knot_sets']` (per mode, linear sets in contact-point coordinates) and `meta['pad_points']`; adjacency by LP feasibility of two knot sets | `pop_round.py` (`adjacency`, `start_modes`, `markov_candidates`) |
| `classify` is keyed on model names starting with `pinch` or equal to `grip3d` | `pop_round.py` |
| Face loop to generalize | `scripts/pop_models.py` `pad_rows` (M1a), object-frame version in `pinch_tilt` |
| Hand-off conventions to generalize: jaw target = opening - fn / kp (kp 400) + 2 mm; wrist x scheduled while pads are above the cube; yaw wrapped to the nearest face pair | `scripts/xfer_grip.py:build_us` |
| Polish entry points: `--from-us`, `--lpec`, `--cycle`, `run_round(U_from, lpec_round)` | `../handoff_2026-11-25_mech/scripts/lfddp_v_dump_rp.py:283-309, 583` |
| Honest-judge drivers and the proximal polish | `scripts/pol.sh`, `scripts/pol_prox.sh`, `scripts/plfv_r2p.py` |
| tap venv: scipy 1.18.1 (HiGHS `linprog`), clarabel 0.11.1, casadi 3.8.2, mosek; **no** cvxpy, gurobipy, trimesh, mujoco | checked |
| Gripper tasks available: `GripperCubeLift`, `GripperCubeLiftAligned`, `GripperCapsuleLift`, `GripperTallBoxLift`, `GripperCubeRockLift`, `GripperCubeStack` | `../handoff_2026-11-23_bench/scripts/bench_tasks.py` |

### 7.2 Scripts to write (all in `scripts/geo/`)

| script | venv | content |
|---|---|---|
| `patches.py` | mujodico | patch list from a MuJoCo model and body name -> `.npz`; self-check against M1a's faces |
| `wrench_lp.py` | either | B1, B3 (and B2 behind a flag); reads a patch list, writes `_round.npz` in the `pop_mroot.py` format |
| `pop_gen.py` | tap | generated `StromOCP` from a patch list; flags `free=cells|merged`, `frame=world|object`, explicit cover; `meta` complete for `pop_round.py` |
| `prior_swap.sh` | tap | E1 driver: one seed range, one prior, through rounding and P0 |
| `kseed.py` | mujodico | batched kinematic seed, controls, P0 and dt/2 rollouts under the stated judge |
| `plfv_geo.py` | mujodico | E7 wrapper around the polish driver (process-local patch) |
| `geo_score.py` | either | E1, E3 and E9 tables from result rows |

Do not edit either package, the `tap_sos_jax*` trees, or the shared scripts of this folder. An edit of the mujodico
package invalidates the export cache; other sessions are running.

## 8. Protocol rules

1. State the judge next to every rate. Honest judge for gripper and Allegro, base law for the old 2D tasks.
2. Paired seeds, same node; at least 20 seeds or the paired 40; 2 of 20 and 3 of 40 are noise.
3. Rerun a reference arm whenever it is compared on a different node or after a code change.
4. Report front-end time split by stage, build / compile separate from per-seed time.
5. A generated model must pass its witness (violation <= 1e-7) before any relaxation result is read.
6. Classify plans before counting solves. Report coarse and dt/2-robust rates separately.
7. No cost term that names a contact, no subgoals, no windows in the polish. The hand-off passes initial controls only.
8. Every oracle is compared against the uniform prior on the same sampler; an oracle that does not beat uniform is
   not credited with the result.
9. Negative results go in `NOTES_geo.md` with the signature from section 5.

## 9. Decisions that are the user's

1. **Sampling from an LP prior.** The 2026-12-01 exception covered sampling driven by a relaxation's moments. Plan B
   samples from the activities of a linear program. Confirm this is within the exception.
2. **`KSEED` as initialization.** It turns a sampled slot -> patch assignment into initial controls. No cost term is
   added to the LMS / PLF-V problem. Same status as the R2P hand-off approved on 2026-12-01; confirm.
3. **Stall-triggered oracle (B4, E7).** It re-plans the remaining horizon from the incumbent's true state. That is
   close to a continuation step, and the standing instruction is no windows or subgoals. E7 does not start without
   approval.
4. **Nominal object path inside the LP.** It is used only to compute the prior; the solver's cost is unchanged.
   Say so if this reads as a subgoal.
5. **New task classes** for the non-convex lift in E5.
6. **GPU budget** for E3 (several builds up to 30 min each) and E8.

## 10. Effort (estimates, unmeasured)

| step | effort | compute |
|---|---|---|
| E0 | half a day | one H100 for roots, 8 CPU cores for rounding |
| E1 | half a day to one day (LP for the planar pinch is ~100 lines) | CPU; H100 for P0 / polish |
| E2 | 1-2 days | CPU |
| E3 | 1 day | one H100, several builds |
| E4 | 2 days | one H100 |
| E5, E6 | 1-2 days each | one H100 |
| E7 | 1-2 days, after approval | one H100; gate on the usual nodes |
| E8 | 3-5 days | H100 / H200 |

Stop rules: HA1 failing stops Plan A until fixed. HB1 failing at the uniform level stops Plan B. HK1 failing after
FB-2 keeps the hand-written `XFER` and limits both plans to the families it covers.

## 11. First three actions

1. E0-a and E0-b: rerun the two reference arms, then `pop_mroot.py ... --cover raw` and `--cover supp` on M1a
   (`dmax` 0.03, seeds 0-19) and round them. Post clique sizes, times and LIFT-HELD in `NOTES_geo.md`.
2. Write `wrench_lp.py` for the planar pinch with hard-coded faces, write the `_round.npz` files for Aligned s0-19, and
   run the E1 row "wrench LP, gamma 0.1" through rounding and P0. This single row decides most of the plan.
3. Read the concurrent session's `grip3d` results (build time, largest block, per-seed time) and put them in the
   table of section 1.2 in place of my estimate.
