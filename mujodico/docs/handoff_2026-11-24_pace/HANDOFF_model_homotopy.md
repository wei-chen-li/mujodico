# Replacing the closure cost with model-level homotopies: plan (2026-11-25)

Status: **plan only.** Nothing in this document has been run in the solver. The only new evidence is a re-read of
stored rows (section 1) and a code read (section 4.2). Builds on `HANDOFF_closure.md` (sections 1-12),
`HANDOFF_reliability.md` (section 10) and `DESIGN_coupled_ff_friction.md`.

All paths are relative to this folder (`mujodico/docs/handoff_2026-11-24_pace/`) unless they start with `../` or
`mjx/`, `trajopt/` (package paths under `mujodico/`).

Task conventions as before: `GripperCubeLift`, real start, H = 50 steps of 0.05 s, all-zero controls, true-law
metric < 0.01. Seeds 0-19 for pilots, 20-39 for confirmation.

## 0. Summary

The closure cost works (cube 15-16/20 with joint-speed smoothness) but it is a grasp-promoting cost: it fails
AllegroPen as an always-on term and it causes the juggling. This plan tests four general-purpose replacements, in
priority order:

| | Method | Kind | What it changes | Vanishes at |
|---|---|---|---|---|
| A | Shape rounding | dynamics (geometry) | boxes are rounded (filleted) in the planning model | fillet 0 = true box |
| B | Object viscosity | dynamics | free objects lose a fraction of their velocity each step | beta 0 = true law |
| C | Smoothness term, unit-consistent | cost (regularizer) | form of the existing `SMOOTH_KAPPA` term | already passes the gate |
| D | Robustness judge | plan selection | which solved plan is returned | no change to discovery |

A is the main bet. The capsule arms are already "A with the anneal missing", and they are the strongest result in
the two earlier handoffs. B is tested first as a diagnostic, like the capsule was. C and D are cheap and independent.

## 1. Evidence this plan rests on

From `HANDOFF_reliability.md` section 10 and a re-read of `results/closure/rows_snap.jsonl` (2026-11-25; last row
per task, label, seed):

| Arm | Cube | Capsule |
|---|---|---|
| No term (B0 / CB0, CB0c) | 0/19 | 6/20, 5/20 |
| Smoothness only (J1 / CJK, CJKc) | 1/20 | 14/20, 14/20 |
| Closure w 0.3 (K03 / CK03) | 7/20 | 13/20 |
| Closure + smoothness (KJ1, KJ1c / CKJ1) | 15/20, 16/20 | 20/20 |

How the solves happen (same rows):

| Arm | Solved | Solved with zero LPEC rounds | Median iterations (solved) | LPEC share of wall time |
|---|---|---|---|---|
| Cube KJ1 | 15 | 2 | 765 | 54% |
| Cube K03 | 7 | 0 | 895 | 50% |
| Capsule CKJ1 | 20 | 13 | 127 | 29% |
| Capsule CK03 | 13 | 8 | 192 | 35% |
| Capsule CJK | 14 | 3 | 396 | 40% |
| Capsule CB0 + CB0c | 11 | 11 | ~80 | 45-51% (misses) |

LPEC share = sum of distinct `t_round` values per run over total time. Wall times are from contended CPU slices, so
iteration counts are the cleaner comparison.

Other facts used below:

- Cube miss classes: B "touches but never opposed" 51%. B-top is a plateau. B-side is a contact-pinned minimum: any
  move shoves the cube (`interp_barrier`, closure log 23:40).
- True face normals in the closure term: 0/19, because all four pads see the same nearest cube corner (`chk_a2.py`).
- Yaw is not the bottleneck (aligned cube 8/20). Horizon is not (H60 3/16, H70 6/16).
- Without closure the plans are steady (capsule CJK: 13/14 no drop, 1 wrist reversal median). With it, 7 reversals.
- `R` penalizes only the servo target's offset from the start pose: about 0.01 over a whole plan. Robot motion is
  otherwise free. (`../handoff_2026-11-23_bench/scripts/bench_tasks.py`, `R = diag(1e-2 x3, 1e-3 x3, 1e-1 x jaws)`.)

Reading: the smoothed contact law blurs the gap along the contact normal only. On a box the normal is constant over
each face and turns 90 degrees at an edge, so "which face, and where on it" has no gradient. A round object turns
the normal continuously. This reading is an inference; experiment P-A2 tests it directly.

## 2. Constraints and design rules

User constraints (unchanged): no random sampling, no informed initial guesses, no cost that prescribes which robot
part touches which object, no windows or subgoals, no explicit search over contact sequences.

Rules taken from the negative results:

| Rule | Evidence |
|---|---|
| A model change may take options away from the object. It may not let the object move without the robot. | Virtual forces, adhesion and per-face forces all collapsed at hand-off (bench 5.7, `NOTES.md`). |
| The change must be zero in the true-law judge. | Every result is certified by the true law. |
| Planning model and force-application step must see the same geometry and damping. | Root cause of 2026-11-24: a lifted model that differs from `true_step` gives plans that do not exist. |
| A new term must be scale-free. | Absolute `SMOOTH_JV 1` failed the push tasks; `SMOOTH_KAPPA` passed. |
| Nothing is adopted without seeds 20-39 and gate O. | Differences of 1-2 solves in 20 are noise here. |

Reduced gravity on objects is excluded by the first rule (the table's far-field tail would levitate the cube).

## 3. Goals, metrics, statistics

Reported for every arm (scripts exist unless marked new):

- Solve rate (true metric < 0.01), with the same-seed counts of the references J1 (1/20), K03 (7/20), KJ1 (15/20).
- Solves with zero LPEC rounds, LPEC rounds per run, iterations, wall time (phase 1 + phase 2 where there are two).
- Miss classes A-E (`scripts/diag_misses.py`), validity (`scripts/plan_check.py`), steadiness (`scripts/juggle_stats.py`).
- New in D: robustness score rho (section 7).

Targets:

| Target | Number |
|---|---|
| Cube lift without any closure cost | >= 10/20, confirmed on seeds 20-39 |
| Stretch: match closure + smoothness | >= 14/20 |
| Time | median iterations of solved runs <= 400 (KJ1: 765); LPEC rounds per run <= 1.5 (KJ1: 2.5) |
| Reliability | >= 10 of the solved plans with no drop and <= 2 wrist reversals |
| Old examples | gate >= 88/90, knob 20/20, AllegroPen 2/2, AllegroCube 2/2 |

Statistics: paired seeds. Against J1 (1/20), 7/20 is the smallest count that is a clear effect (Fisher p about
0.04). Against KJ1 (15/20) a difference below 4 solves is not readable at n = 20. Any adopted setting is rerun on
seeds 20-39. A no-closure, smoothness-only cube baseline on seeds 20-39 does not exist yet and must be run (label
J1c) alongside the first confirmation.

## 4. Method A: shape rounding

### 4.1 Definition

Pad sphere (centre `p`, radius `r_s`) against a box with half-sizes `h`, blur `g` in [0, 1]:

```
rho   = g * min(h)                    fillet radius
core  = h - rho                       shrunken box
q     = clip(p_local, -core, core)    closest point of the core
dist  = |p_local - q| - rho - r_s
n     = unit(p_local - q)             (face normal of the core if p is inside it)
```

`g = 0.001` is today's collider. `g = 1` turns the cube into its inscribed sphere and a bar `(a, a, L)` into a
capsule of radius `a`, i.e. the medial-axis blob that the closure term approximated with wrench directions on the peg.

Properties:

- The rounded shape lies inside the true box. A grasp planned on it meets the true faces earlier: at `g = 1` on the
  5 cm cube a pad sphere 1 cm off the face centre sees a gap 2.1 mm larger than the true one, which is 0.8 N more
  grip at kp 400. The error is on the safe side (tighter, not looser).
- The unsafe case is a corner: a pad that passes where the true corner is. Diagnosed in 4.6 (class H1).
- Table support is untouched (plane-box is a different collider), so a rounded cube does not roll.

### 4.2 What already exists in the code

- `mjx/_src/collision_primitive.py:194` `_sphere_box(..., fillet_radius)` is exactly the collider above. `sphere_box`
  (line 255) calls it with `fillet_radius = 0.001 * min(box half-size)`.
- The collider table is patchable per process: `../handoff_2026-11-23_bench/scripts/table_contacts.py` replaces
  `(PLANE, BOX)` in `collision_driver._COLLISION_FUNC` the same way.
- The collider wrapper receives the model `m` (`collision_primitive.py:30`).
- Planning and judge use different model objects. Planning: `IppasLiftedMultipleShooting(task, ..., **LMS_KW)` with
  `far_field_margin = 0.01`, stored as the static float `m.opt._impl.contact_far_field_margin`. Judge:
  `truem = IppasLiftedMultipleShooting(task)` with the default -1.0 (`lfddp_v_bench.py:327-328`,
  `trajopt/_src/transcriptions.py:106-125`, `mjx/_src/types.py:536`). `simtools.sim_true` also builds a default model.
- Inside one transcription, the consistency map (`step1`) and the force-application step (`step2` ->
  `_step_given_efc_force(model, ...)`) both derive from the same `model`, so a property keyed on the model is seen
  by both.
- Do NOT key the fillet on `m.opt._impl.contact_smoothing`. `true_step` computes the forces with the level's
  smoothing but applies them through `_step_given_efc_force(model, ...)` with the base model. A fillet that follows
  the smoothing would make the judge's two halves disagree.

### 4.3 Implementation

New file `scripts/round_patch.py`, hooked in `../handoff_2026-11-23_bench/scripts/plfv.py` next to the other patches
(`ROUND_G` > 0 triggers it; requires `IPPAS_EXPORT=''`).

```
ROUND_G       blur of planning models (default 0 = off)
ROUND_GJ      blur of judge models (default 0 = sharp judge; = ROUND_G solves the rounded task self-consistently)
ROUND_SCOPE   robot (default): only pairs whose sphere belongs to a body under an actuated joint
              all: every sphere-box pair
ROUND_MODE    in (default, inscribed) | normal (fallback FA-3)
```

- Replace `(SPHERE, BOX)` in `_COLLISION_FUNC` with a collider that picks `g` at trace time:
  planning model (`contact_far_field_margin >= 0`) -> `ROUND_G`; otherwise `ROUND_GJ`. Assert the marker is a Python
  float at trace time and raise if it is traced.
- Scope mask: a static per-geom table `is_robot_geom` (bodies under actuated joints, as
  `reach_patch._robot_bodies`), indexed with the pair's sphere geom, `jp.where(mask, g, 0.001)`. With scope `robot`,
  cube A's corner spheres against cube B's box stay sharp, so stacking still has a flat top to rest on.
- Rows record `round_g`, `round_gj`, `round_scope` in `cfg`.
- If the method is adopted: replace the marker by a dedicated field `contact_fillet` beside
  `contact_far_field_margin` in `mjx/_src/types.py` and `transcriptions.py` (package edit; invalidates the export
  cache once).

Phases (no solver edits):

1. Phase 1: PLF-V with rounding on. Two judge variants: rounded judge (`ROUND_GJ = ROUND_G`; phase 1 solves the
   rounded task, the capsule setting) and sharp judge (`ROUND_GJ = 0`).
2. Phase 2: unmodified PLF-V, `--from-us` the phase-1 plan. `scripts/export_plans.py` already writes
   `<label>_<Task>_<seed>.npz` (incumbent) and `<label>work_...npz` (working plan). Use the incumbent when phase 1
   solved, else the working plan.

The offline tools (`diag_misses`, `juggle_stats`, `plan_check`) run without the patch, so applying them to phase-1
plans gives the sharp-law "direct transfer" number at no cost.

### 4.4 Unit tests (`scripts/test_round.py`, CPU, minutes)

| Id | Check | Pass |
|---|---|---|
| U-A1 | `g = 0.001` against the package collider, 1000 random sphere-box poses | dist, pos, frame identical |
| U-A2 | `g = 1` cube against sphere-sphere of radius `h`; bar against sphere-capsule | max error 1e-9 |
| U-A3 | value, gradient, Hessian finite, including sphere centre inside the core | 0 non-finite in 1000 |
| U-A4 | patch on with `ROUND_GJ = 0`: witness true metric and `sim_true` states, CubeLift seeds 0-2 | bit-identical to patch off |
| U-A5 | planning model: lifted dynamics with `cf = Phi` against `true_step(x, u, eps)` along the witness | equal to 1e-9 (step1 and step2 see the same geometry) |
| U-A6 | scope `robot`: distances of all non-robot pairs; `check_table.py` rest drift | identical; drift <= 0.5 mm |
| U-A7 | LPEC step: which model `lpec_step` reads its gaps from (`_mk(task, S, truem, lms)`, `lfddp_v_bench.py:435`) | gaps equal the planning model's at a test state; if it reads the judge model, pass the planning model |
| U-A8 | seconds per IP iteration and per LFDDP linearization | within 5% of patch off |

### 4.5 Probes before spending solves (CPU, under an hour in total)

**P-A1 Witness in the rounded model.** Roll the certified witness in the rounded smoothed planning model at sigma
1, 0.1, 0.01, 1e-3 for `g` in {0.3, 0.6, 1}, seeds 0-2. Pass: metric < 0.01 at sigma <= 1 for every `g`. A fail
means the true solution is not a solution of the rounded model (for example the cube spins in a round pinch); go to
FA-2 before any solver run.

**P-A2 Barrier along the line to the witness.** `scripts/interp_barrier.py` with the closure weight set to 0 and the
rounding patch, on stored stalled plans WITHOUT closure (B0 and J1 plans in `results/node_archives`; classify with
`diag_misses.py` first and take 2 of class A, 2 B-top, 3 B-side). For `g` in {0, 0.5, 1} record the first-step slope
and the barrier height (max J along the line minus J at the plan), at sigma 1, 0.1, 0.01. Supports the mechanism if
the barrier falls by half or more on at least 3 of the 5 B plans. The witness is used only as a reference direction.

**P-A3 Far-field gradient.** As `scripts/smooth_probe.py` at the hold plan, `g` in {0, 1}. Expected: still flat from
far (rounding does not create attraction; the approach comes from the IP barrier). Recorded so that the write-up does
not over-claim.

### 4.6 Experiments

Job lines use `LFV=bench JAX_PLATFORMS=cpu` and `scripts/node_queue.sh`, one seed per line, as in
`scripts/jobs_cjk_*.txt`.

**E-A1 Pilot (cube, seeds 0-19).**

| Label | Phase-1 settings | Capsule analogue |
|---|---|---|
| RB | `ROUND_G=1 ROUND_GJ=1`, no cost term | CB0 6/20 |
| RJ | `ROUND_G=1 ROUND_GJ=1 SMOOTH_KAPPA=0.01` | CJK 14/20 |
| RJs | `ROUND_G=1 ROUND_GJ=0 SMOOTH_KAPPA=0.01` (sharp judge) | none |
| RBh, RJh, RJsh | phase 2 from each: `SMOOTH_KAPPA=0.01` (none for RBh), rounding off, `--from-us` | |

Example line:
`JAX_PLATFORMS=cpu LFV=bench ROUND_G=1 ROUND_GJ=1 SMOOTH_KAPPA=0.01 GripperCubeLift 3:4 RJ rj.jsonl`

Read-outs: phase-1 solves on the rounded task; direct transfer (sharp-law metric of phase-1 plans, offline);
phase-2 solves; kept / lost / gained; LPEC rounds; iterations; total time; miss classes; steadiness.

| Gate | Condition | If it fails |
|---|---|---|
| Mechanism | RJ phase-1 solves >= 10/20 | FA-1 |
| Transfer | phase 2 keeps >= 75% of phase-1 solves | classify with the table in 4.7, then FA-2 / FA-3 / FA-4 |
| Works | RJh or RJsh >= 10/20 with no closure cost | 9.1 |
| Clear effect | >= 7/20 (J1: 1/20) | below this, A is not the lever on the cube |

**E-A2 Blur dose.** `g` in {0.3, 0.6} with the better judge variant of E-A1 (labels RJ03, RJ06) plus hand-off. The
smallest blur that still discovers has the smallest hand-off gap.

**E-A3 Chain anneal.** Phases `g` = 1 -> 0.5 -> 0.2 -> sharp, each `--from-us` the previous one, budget
`--total-budget 150` for the middle phases (label RJc). Run if the transfer gate fails, or once for comparison with
the one-step hand-off. Each phase costs a compile (4-5 min).

**E-A4 What closure still adds.** RKJ = rounding + `CLOSURE_W=0.3 CLOSURE_ELL=0.05` + smoothness, hand-off with
closure off (analogue CKJ1 20/20). If RKJ - RJ <= 2 solves, closure is dropped from the pipeline.

**E-A5 Confirmation.** Best arm on seeds 20-39, with J1c (smoothness only, no rounding) on the same seeds.
Reference: KJ1c 16/20.

**E-A6 Other gripper tasks.** `FULLLAW=1`, GripperCubeStack, PegInsert, Drawer, LegTwist, seeds 0-4, best setting,
scope `robot`, one solve per allocation (the 42 GB OOM lesson). Baselines: all 0 except Drawer 2. The peg and leg
become capsules, which is the case where the closure blob needed wrench directions.

**E-A7 Allegro tool tasks.** AllegroHammer (box head) and AllegroEraserWipe (box block), seeds 0-1, one job at a
time on an H200 with `MEMFRAC=0.6`, `plan_check` on every plan. Lower priority; only after E-A5.

**E-A8 Gate O** (section 8).

### 4.7 Hand-off failure classes (phase-1 plan rolled out under the sharp law)

| Class | Signature (new script `scripts/diag_round.py`) | First response |
|---|---|---|
| H1 Corner strike | a pad sphere's signed distance to the TRUE box goes below -1 mm before the grasp; jaw axis more than 20 degrees from the nearest face normal | E-A3 chain; E-A2 smaller `g`; FA-3 |
| H2 Top-edge strike | the first true-box contact is on the top face or a top edge, cube pushed down or tilted | same as H1 |
| H3 Loose or shifted grip | opposed pads, cube slips or rotates in the grip after sharpening | phase 2 with a longer budget; check the 2.1 mm gap offset; chain |
| H4 Model mistrust loop (sharp judge in phase 1 only) | many `vcycle-mistrust` / `mistrust-sharpen` events, no accepted progress | use the rounded judge in phase 1 |
| H5 Phase 2 leaves the grasp | `held` in the phase-1 plan, not in the phase-2 result | start phase 2 at a fine level (`--lpec-start fine`, `--sig0 0.1`); chain |

## 5. Method B: object viscosity

### 5.1 Definition

For every free-joint object, damping on its six dofs:

```
b_lin = beta * m / dt          b_rot,i = beta * I_i / dt        (I_i: principal inertias, m.body_inertia)
```

With the implicit integrator a free body keeps the fraction `1 / (1 + beta)` of its velocity per step. Numbers for
the 0.1 kg cube at dt 0.05 and `beta = 1`: `b_lin` = 2 N s/m; drag on a carry at 8 cm/s is 0.16 N against 1 N of
weight; a 1 m/s toss rises about 5 cm in total; an unsupported cube sinks at up to 0.49 m/s.

It follows the first design rule: the object becomes harder to move, never easier. Known side effect: a dropped cube
falls more slowly in the planning model, which makes re-catching easier there (class V1 below).

### 5.2 Experiments

**E-B0 Unit checks.** Free-flight velocity ratio per step equals `1 / (1 + beta)` within 1%; lifted equals true on
the witness; carry drag equals `beta m v / dt`.

**E-B1 Diagnostic: is ballistic object motion a hard part?** Task variants `GripperCubeLiftVisc03 / Visc1 / Visc3`
in `bench_tasks.py` (set `model.dof_damping` on cube A's dofs after compile; true law viscous too, like the capsule
diagnostic). Certify the witnesses with `scripts/cert_variants.py` (3 seeds, metric < 0.01, rest drift).

| Label | Task | Settings |
|---|---|---|
| VB | Visc1 | no term |
| VJ | Visc1 | `SMOOTH_KAPPA=0.01` |
| VKJ | Visc1 | closure 0.3 + smoothness |
| VJ03, VJ3 | Visc03, Visc3 | `SMOOTH_KAPPA=0.01` |

Read-outs as section 3, plus the B-side share of misses. Gate B: VJ >= 7/20 (J1: 1/20), or VKJ keeps KJ1's solve
count with clearly steadier plans (no-drop share up by 30 points or wrist reversals median <= 2). If neither, stop B.

**E-B2 Planning-only viscosity.** Edit in the bench solver copy (back up to
`results/closure/lfddp_v_bench_pre_visc.py.bak` first): with `VISC_BETA` > 0 build every planning object (`lms`,
the `LFDDP` instance `S`, the LPEC model) from a copy of the task whose model carries the damping, and `truem` from
the original task. Check with a U-A4-style test that the judge is unchanged. Phase 2 = unmodified hand-off. Labels
VpJ (viscosity), RVJ (rounding + viscosity).

**E-B3 Anneal.** Chain `beta` = 1 -> 0.3 -> 0 by `--from-us`, only if E-B2's hand-off loses solves.

| Class | Signature | Response |
|---|---|---|
| V1 Slow-fall catch | planning-model plan drops and re-catches; true law drops for good | lower `beta`; FB-1 |
| V2 Drag stalls the lift | plans stop below the goal height at about the drag-limited speed | lower `beta`; longer horizon is NOT the fix (T1 falsified) |
| V3 Hand-off loss | solved in the viscous model, thrown or dropped under the true law | E-B3; phase 2 with `SMOOTH_KAPPA 0.03` |

## 6. Method C: the smoothness term

### 6.1 Why it helps (stored data only, no solves)

New script `scripts/mech_smooth.py` on stored rows and plans (`results/closure/plans_kj1`, `plans_e31`,
`rows_snap.jsonl`), KJ1 against K03 on the seeds KJ1 gained {1, 3, 5, 8, 10, 13, 16} and on the shared solves:

| Hypothesis | Measure | Supported if |
|---|---|---|
| C1 Gentle contact | cube speed at the first pad contact; cube displacement before the first opposed contact (true rollouts) | KJ1 median at most half of K03's |
| C2 Conditioning | accepted step size and LM regularization in the row traces; IP iterations until the true law first responds | KJ1 has more full steps or lower regularization |
| C3 Different LPEC start | true metric and miss class of the plan entering the first LPEC round | KJ1 enters with more straddles (class C/D) than K03 (class B) |

Verify the column order of `trace` in `lfddp_v_bench.py` before reading step sizes from it. The outcome decides
which form in 6.2 to prefer: C1 points at contact-relative forms, C2 at any curvature on the robot dofs.

### 6.2 Unit-consistent forms

`SMOOTH_KAPPA` sums squared joint speeds, which mixes m/s (wrist slides, jaws) and rad/s (wrist hinges, Allegro
joints). Add `SMOOTH_FORM` to `scripts/smooth_patch.py`:

```
joint   (current)  w * sum_j v_j^2                                 w = kappa * max diag(Q)
ke                 w * sum_j (M_jj(q0) / max_j M_jj(q0)) v_j^2     diagonal of the mass matrix at the start pose
geom               w * sum_g |J_g(q) v|^2 / n_g                    Cartesian speed of the robot's contact geoms
                                                                   (the geoms that appear in the contact list)
```

`geom` has the same length unit as the object position weights in `Q`, and it weights each joint by the lever arm it
has on the parts that can touch things. It reads robot geoms from the contact list only, like the closure term did.

Arms (20 seeds each): cube closure + smoothness (reference KJ1 15/20), capsule smoothness only (reference CJK
14/20), and, if A works, the best A arm. Labels KJ1ke, KJ1gm, CJKke, CJKgm. Pass: within 1 solve of the reference
on both tasks. A form is preferred over `joint` only if it also passes gate O and does at least as well on AllegroPen
and AllegroCube with more seeds (pen is one instance; run 4 repeats, AllegroCube seeds 0-5).

Still open from `HANDOFF_reliability.md` section 10: the kappa margin on the gate (0.003 and 0.03).

## 7. Method D: robustness judge and selection

### 7.1 Definition

A plan is robust if its open-loop true-law rollout still solves under small constant forces on the scored object.

```
P        = { +-alpha m g e_x, +-alpha m g e_y, +-alpha m g e_z }       6 perturbations
rho(us)  = fraction of P whose rollout has metric < 0.01
worst    = largest metric over P
```

New file `scripts/robust_judge.py`: a true-law step (smoothing 0) with a generalized force on the object's
translational dofs, set as `qfrc_applied` for the constraint solve AND passed as `qfrc_extra` to
`_step_given_efc_force`. (The stock `true_step` cannot do this: the second half builds fresh data, so an applied
force would be dropped there.) Unit check: zero force reproduces `sim_true` bit for bit.

### 7.2 Experiments

**E-D1 Calibration.** Witnesses of CubeLift, CapsuleLift, CubeStack, seeds 0-2, `alpha` in {0.05, 0.1, 0.2, 0.3,
0.5}. Use half of the largest `alpha` at which every witness passes all six.

**E-D2 Does rho measure what the juggle statistics measure?** `scripts/robust_stats.py` on all stored solved plans
(about 150: K03, KJ1, KJ3, CJK, CK03, CKJ1, P3KJ1, RS10; labels in `results/closure/juggle_0715.jsonl`). Pass: rho
separates "no drop and held >= 90%" from the rest with AUC >= 0.8, and the arm ordering is CJK, KJ3 > KJ1 > K03.
No solves needed.

**E-D3 Selection in the solver.** `SELECT=robust` in `lfddp_v_bench.py`, beside `SELECT=cost`:

- evaluate rho only when the plain metric is < 0.01 (six extra true rollouts);
- key = metric if unsolved; 0.002 if solved and rho = 1 (below `--stop-tol`, so the run stops); otherwise
  `0.005 + 0.005 (1 - rho)` (the run continues, as under `SELECT=cost`);
- `ROB_EXTRA` (default 200) caps the iterations spent after the first plain solve; rows report the plain metric, rho
  and the iteration of the first plain solve.

Arms: best discovery setting with and without `SELECT=robust` (20 seeds), and a polish arm (`--from-us` the solved
plans, `SELECT=robust`, `SMOOTH_KAPPA=0.03`). Pass: median rho up by >= 0.3 or >= 10 plans with no drop and <= 2
reversals, time overhead <= 20%, at most 1 solve lost.

## 8. Old examples (gate O) and generality

Required before any default changes. `scripts/gateK.sh <label> ENV=VAL ...` runs the vgate set + knob + AllegroPen
x2 + AllegroCube 0:2 with the Gurobi license sourced.

| Setting | Tasks it touches | Watch for |
|---|---|---|
| Rounding, scope `robot` | PushBox2d, PushT2d, AllegroCube (sphere against box) | planar boxes: `min(h)` may be the out-of-plane half-size, so the blur is small there; record the effective fillet per task |
| Viscosity | every task with a free-joint object (Allegro ball, cube, pen); planar slide/hinge objects are not free joints, so the push tasks are untouched unless the rule is extended | in-hand gaiting that relies on the object coasting |
| Smoothness form | all | push tasks at small Q scale |
| `SELECT=robust` | none during discovery | time after the first solve |

Two modes each: always on in planning with the true-law judge (how the gate runs), and phase 1 + hand-off. Pass:
gate >= 88/90, knob 20/20, pen 2/2, AllegroCube 2/2.

Optional, because it is where rounding could help an old task: PushT2dHard seeds 0-29 with rounding (reference
V14 29/30) and PushT2d. The T misses were "wrong face / inner corner" basins.

## 9. When things go wrong: fallback methods

### 9.1 Method A

**FA-1 Rounding on the cube does not behave like the capsule** (mechanism gate fails). The capsule differs from a
rounded cube in height (8 vs 5 cm), top shape and table support. Isolate with two cheap variants: (a) an anisotropic
fillet, rounding only the vertical edges (cylinder-like) or only the top (dome), via per-axis `rho`; (b) a capsule
of cube height (`GripperCapsuleLift5`: radius 2.5 cm, half-length 0, on the same feet). 20 seeds each with
smoothness only. This tells which flat (top or sides) carries the capsule effect. If neither variant reproduces
14/20, the capsule result is about something other than roundness (height above the table is the next suspect);
report and stop A.

**FA-2 The witness does not survive in the rounded model** (P-A1 fails). Reduce `g` until it does and use that as
the ceiling for E-A1; or round only against the far field (blend `g` to 0 for gaps below 5 mm with a smoothstep in
the collider, so real contact is always with the true box).

**FA-3 Normal blur instead of shape blur** (for H1/H2: pads placed inside the true corners). `ROUND_MODE=normal`:
keep the true gap and contact point of the sharp box, replace only the contact normal by the rounded shape's normal.
No coarse plan can penetrate the true box, and the force direction still turns continuously. The force field is no
longer the gradient of a shape; U-A5 must still pass (step1 and step2 use the same normal). Test with P-A1, P-A2,
then E-A1's RJ arm.

**FA-4 Level-coupled anneal inside one solve** (if the chain E-A3 works but its compiles and restarts cost too
much, or if intermediate blur matters within the ladder). Requires the level in the force-application step:
add an argument to `dynamics` / `_step_given_efc_force` in `trajopt/_src/transcriptions.py` (or a traced
`contact_fillet` model field replaced per call, as `contact_smoothing` is in `step1`), and pass the level from the
IP parameters and from `LFDDP` in the bench copy, as `aux_w` is passed today through `Pof(boosts, sig)`. Schedule:
`g = clip(log10(sig / sig_min) / log10(sig0 / sig_min), 0, 1) * ROUND_G`. Checks: U-A5 at every level; V14 path
bit-identical with `ROUND_G = 0`. Estimated one day.

**FA-5 Flats remain on non-cubic boxes** (drawer, T bar: `min(h)` limits the fillet). Superellipsoid blur for
sphere-box pairs, `|x/a|^p + |y/b|^p + |z/c|^p = 1` with `p` from 2 upward; closest point by a fixed number of
Newton steps. Only if E-A6 shows class B misses on such objects while the cube and peg work.

**FA-6 Rounding works only with closure** (E-A4: RKJ far above RJ). Keep closure as a phase-1-only term with
hand-off (it is then off for the returned plan), and check its interaction with gate O in hand-off mode only.

**FA-7 Neither A nor B gives a no-closure cube result >= 7/20.** Run the pipeline already recommended in
`HANDOFF_reliability.md` section 10 item 3 as the fallback deliverable: KJ1 -> (closure off, kappa 0.03) on seeds
0-39. Then stop and discuss: the remaining generic lever is a contact-mode step at stalls, which the user has
excluded so far.

### 9.2 Method B

**FB-1 Slow fall is exploited.** Damp only the horizontal and rotational dofs, or replace damping by a velocity
carry-over factor applied to the inertial term only (`M (v+ - gamma v) / dt`, `gamma` < 1), which leaves a falling
body's terminal behaviour closer to the true law. The second needs an edit of the integrator call in the bench copy.

**FB-2 Viscosity helps the diagnostic but not as a planning-only change.** Then the benefit is a property of the
task physics, not a homotopy; report it as a task-design finding (as with the at-rest goal) and drop B.

### 9.3 Method C

**FC-1 No form beats `joint`.** Keep `SMOOTH_KAPPA 0.01` as is; no further work.

**FC-2 Mechanism is C1 (gentle contact) and A/B fall short.** Test a contact-relative regularizer in a polish phase
only: `w * sum_i a(phi_i) |v_rel,i|^2` over listed contacts, with the activation `a` from the true gap. It must not
run during the lifted IP exploration: that phase relies on fictitious lifted forces across a gap, and a slip penalty
there would penalize the discovery mechanism itself.

### 9.4 Method D

**FD-1 rho does not separate** (E-D2 AUC < 0.8). Change the perturbation, in this order: object start offsets of
+-3 mm in x and y; a one-step time shift of the controls; a relaxed bar (metric < 0.02). Re-run E-D2 (minutes).

**FD-2 No robust plan is ever visited.** Polish arm with `SMOOTH_KAPPA 0.03` (P3KJ1 kept 15/15 solved and cut
speed); raise `ROB_EXTRA`.

**FD-3 Robustness as a planning cost.** Only if D3 and FD-2 both fail and reliability is still short: polish with
two extra copies of the object's rollout (+-alpha m g along the worst direction found by the judge) sharing the
controls, cost = mean. This triples the dynamics cost of the polish phase, so it is a polish-only option and its
time is reported separately.

## 10. Order, compute, schedule

| Stage | Work | Compute | Wall |
|---|---|---|---|
| 0 | Code: `round_patch.py`, `test_round.py`, `diag_round.py`, Visc task variants + certification, `robust_judge.py`, `robust_stats.py`, `mech_smooth.py`. Run U-A1..8, E-B0, P-A1..3, 6.1, E-D1, E-D2 | 1 CPU slice | half a day |
| 1 | Pilot: E-A1 (60 solves + 60 hand-offs), E-B1 (100 solves) | ~12 CPU slices, 3 solves each | ~3-4 h |
| 2 | By gates: E-A2, E-A3, E-A4; E-B2; C forms (80 solves); E-D3 | same | ~4 h |
| 3 | Confirmation on seeds 20-39 (best arm + J1c); E-A6 (FULLLAW, one per allocation) | same + single-solve allocations | ~3 h |
| 4 | Gate O for every candidate default; E-A7 on one H200 | 1-2 H200 | ~2 h |
| 5 | Results log (section 12), GIF gallery of best and worst plans, summary | - | 1 h |

Per-solve cost so far: 20-40 CPU-minutes for a cube lift (3 per 7-core slice), 25-35 min per FULLLAW solve.

Operational reminders: `source pace_env.sh` before any run that reaches Gurobi; patches need `IPPAS_EXPORT=''`;
outputs are node-local and archived by `node_queue.sh` (never cancel a dispatcher with running solves); one Allegro
job per H200; back up `lfddp_v_bench.py` before each edit, as the earlier `.bak` files in `results/closure/`.

Stop points (discuss before going on): mechanism gate fails after FA-1; transfer gate fails after FA-3 and the
chain; FA-7.

## 11. Hypotheses

| # | Hypothesis | Tested by | Falsified if |
|---|---|---|---|
| A1 | A rounded cube is as discoverable as the capsule | E-A1 RJ phase 1 | < 10/20 on the rounded task |
| A2 | Rounding removes the barrier between one-sided contact and a straddle | P-A2 | barrier unchanged on >= 3 of 5 B plans |
| A3 | A plan found on the rounded cube carries over to the true cube | E-A1 hand-offs | phase 2 keeps < 75% of phase-1 solves, also with the chain |
| A4 | Rounding gives a no-closure cube result at the "works" level | E-A1, E-A5 | best arm < 10/20, or not confirmed on seeds 20-39 |
| A5 | Rounding cuts LPEC use and iterations | E-A1 rows | LPEC rounds per run and median iterations not below KJ1's |
| A6 | With rounding, closure adds little | E-A4 | RKJ - RJ >= 4 solves |
| A7 | Rounding helps the bar tasks (peg, leg) with no wrench-direction design | E-A6 | no solve and no change in miss class |
| B1 | Ballistic object motion is part of the difficulty | E-B1 | VJ < 7/20 and no steadiness gain in VKJ |
| B2 | Viscosity can be confined to planning and removed | E-B2, E-B3 | hand-off loses > 25% of solves |
| C1-C3 | Why smoothness helps (6.1) | `mech_smooth.py` | per row of the table in 6.1 |
| C4 | A unit-consistent form does at least as well and passes the gate | 6.2, gate O | loses >= 2 solves or fails the gate |
| D1 | rho measures steadiness without hand-set thresholds | E-D2 | AUC < 0.8 |
| D2 | Selecting by rho returns steadier plans at small cost | E-D3 | no gain in rho, or overhead > 20% |
| O1 | None of the adopted settings hurts the old examples | gate O | gate < 88/90 or a reorientation regression |

My confidence: A1 likely; A2 and A5 probable; A3 uncertain (the main risk); A4 follows from A1 and A3; A7 open;
B1 uncertain; C4 probable; D1 probable; D2 open.

## 12. Risks

- **Hand-off from round to sharp** is the same kind of step that broke every earlier relaxation. The difference
  claimed here is that the rounded model never lets the object move without the robot, and that its grasps are
  tighter, not looser, on the true box. A3 tests that claim; nothing else in the plan should be read as evidence
  for it.
- **The capsule is an imperfect proxy** for a rounded cube (height, top). FA-1 isolates this.
- **The planning-model marker** (`contact_far_field_margin >= 0`) is a convention, not an interface. U-A4 guards it;
  any new code path that builds a model must be checked against it.
- **Scope `robot`** uses the robot/object distinction from the kinematic tree. It names no contact pair, but it is a
  structural choice; scope `all` is run once on the cube lift for comparison.
- **Seed counts are small**; rules in section 3.
- **Rounding acts on old tasks** with sphere-box pairs; gate O decides.

## 13. Results log

### 2026-11-25 (PACE, 10:00-15:30): plan executed through the stop point of A, plus the capsule-mechanism follow-up

Rows: `results/mh/rows_<wave>.jsonl` (w1 pilot, wc smoothness forms, w2 rounding follow-ups / robust selection / LPEC
speed, h1 hand-offs, fa1 cylinder rounding, w4 normal-only rounding / polish / chain, w5 FA-7, w8-w9 capsule mechanism;
`rows_w6*.jsonl`, `rows_w7*.jsonl` are INVALID box variants, see below).  Node archives (logs, plans):
`results/node_archives/*_jobs_<wave>_<jobid>.tgz`.  Summaries: `scripts/sum_mh.py <rows...>`.  Cube = GripperCubeLift,
20 seeds (0-19) unless noted, true-law judge, all-zero start.  References: J1 1/20, K03 7/20, KJ1 15/20, CB0 6/20, CJK 14/20.

**Code (all env-switched, default off; package untouched).**  `scripts/round_patch.py` (A: ROUND_G / ROUND_GJ / ROUND_SCOPE /
ROUND_MODE in|normal|cyl, keyed on the static far-field marker; None = judge), `scripts/visc_patch.py` (B, planning-only
viscosity; VISC_BETA / VISC_BETAJ) + task variants `GripperCubeLiftVisc03/1/3`, `scripts/smooth_patch.py` SMOOTH_FORM
joint|ke|geom (C), `scripts/robust_judge.py` + `SELECT=robust` (ROB_ALPHA, ROB_EXTRA) in `lfddp_v_bench.py` (D).  Solver
rows now also carry `cfg.env` (patch settings), `lpec[i].hist` (per-round progress), `r_round0` (+ `us_r0` in the npz) and
`robust`.  Tools: `test_round.py`, `test_visc.py`, `test_smooth_form.py`, `pa2_barrier.py`, `diag_round.py`,
`robust_stats.py`, `mech_smooth.py`, `replay_abort.py`, `prep_handoff.py`, `mech_capsule.py`, `cert_mech.py`, `mh_jobs.py`,
`mh_collect_all.sh`, `gather_plans.sh`.

| Id | Result |
|---|---|
| U-A1..A6 | pass exactly (g 0.001 = package collider; g 1 = sphere / capsule to 1e-16; 0 non-finite; non-robot pairs and judge untouched; lifted = true_step to 0) |
| U-A4 | patch on with ROUND_GJ 0: witness rollouts bit-identical |
| U-A7 | LPEC linearizes S.law (planning model) and checks with truem: no change needed |
| U-A8 | no measurable cost (min 53 / 53 / 47 ms sharp / g 0.001 / g 1; first reading 52 vs 34 ms was slice contention) |
| E-B0 | velocity ratio exactly 1/(1+beta); lifted = true; Visc03/1/3 witnesses certify; planning-only patch leaves the judge bit-identical |
| P-A1 | PASS: witness solves in the rounded planning model for g 0.3/0.6/1 at every sigma (also cyl mode) |
| P-A2 | FALSIFIED (A2): rounding RAISES the straight-line barrier on all 5 B stalls (e.g. B-top s15 11 -> 556 at sigma 0.01); first-step slope turns downhill on the A and B-top plans at g 1 |
| E-A1 phase 1 | RB (g 1, rounded judge, no term) 7/20 (0 LPEC rounds, median 349 its); RJ (+kappa 0.01) 3/20; RJs (sharp judge) 0/20; RBs 0/20.  Mechanism gate (RJ >= 10) FAILS |
| E-A1 transfer | direct: 0/7 RB solves survive the sharp law; diag_round: every RB plan is H1 (pads 4-9 mm inside the true corners, jaws up to 32 deg off the faces).  Phase 2: RBh 1/19 (kept 1/7), RBhf (fine-level start) 1/20, RJh 2/20, RJsh 1/20.  Transfer gate FAILS |
| E-A2 | blur dose: RB06 3/20, RB03 2/20 (less blur, less discovery) |
| E-A3 | chain step g 0.5 from RB plans: RBa05 3/20 (keeps 3 of the 7); later steps not run (cannot reach 7/20) |
| E-A4 | RKJ (rounding + closure + smoothness) 12/20 vs RJ 3/20: closure still adds 9 (A6 FALSIFIED); below KJ1 15/20 |
| FA-1a | vertical edges only (cylinder): RBc 3/20, RJc 2/20 -> capsule effect not reproduced: stop point of A reached |
| FA-3 | normal-only rounding: RBn 0/20, RJn 0/20 |
| scope | RBall (scope all) 5/20 |
| E-B1 | VB 0/20, VJ 1/20, VJ03 0/20, VJ3 0/20; VKJ (closure + smoothness, viscous) 14/20 with 57% no-drop vs 33% (KJ1), median wrist reversals 3 vs 5, 5 fully reliable vs 0.  Gate B narrowly FAILS (+24 points < 30; 3 > 2; the slower fall under the viscous law flatters it, class V1).  B stopped (E-B2 not run) |
| 6.1 C1/C2 | mech_smooth (stored KJ1 vs K03): cube speed after first touch 0.10 vs 0.13 m/s (gained seeds), not <= half -> C1 not supported; KJ1 takes FEWER full steps (17% vs 31%) at higher regularization -> C2 not supported.  C3 needs r_round0 (now logged) |
| 6.2 | KJ1ke 13/20, KJ1gm 4/20 (ref 15); CJKke 9/20, CJKgm 7/20 (ref 14) -> FC-1: keep `joint` |
| kappa margin (gate O) | OSK003: 90/90 + knob 20/20 + pen 2/2 + AllegroCube 2/2 (PASS); OSK03: all pass except AllegroPen 0/2.  Margin: 0.003-0.01 safe always-on, 0.03 not |
| E-D1 | every witness (cube, capsule, stack) passes all 6 pushes up to alpha 0.2 (capsule fails at 0.3) -> alpha 0.1 |
| E-D2 | 153 stored solved plans: AUC(rho, steady) 0.82 / 0.83 / 0.84 / 0.85 at alpha 0.05-0.3 (PASS D1); per-arm median rho at 0.1: CJK 0.83, KJ3 0.58, KJ1 0.17, K03c 0.17 |
| E-D3 | KJ1R (SELECT=robust) 14/20 (lost s13, s19, gained s14); median rho 0.17 -> 0.42 (< +0.3), 0 fully reliable plans, same reversals -> FAILS (D2) |
| FD-2 polish | KJ1P (from KJ1 plans, SELECT=robust, kappa 0.03, closure off) 18/20; of 16 exported solved plans 10 no-drop, 3 fully reliable, median reversals 3 |
| FA-7 | KJ1 -> (closure off, kappa 0.03): KJ1Q 18/20 (s0-19), KJ1cQ 17/20 (s20-39) = 35/40 vs closure discovery alone 31/40; steadiness up a little (no-drop 8/18 and 6/17, 2 and 1 fully reliable) |

**Speed-up study (user list).**
- Dedicated hardware, KJ1 s1-3: contended CPU slice 1.0-1.1 s/it (1714 s on s1); dedicated 24-core slice 0.55-0.67 s/it
  (1030 s, IDENTICAL iterates: CPU is deterministic); dedicated H200 0.22-0.43 s/it (481-842 s; different iterates, s1 missed
  once).  Latency x1.7 (CPU) / ~x4 (H200), but throughput is highest on packed CPU slices (~7 it/s per slice vs 1.7 dedicated
  CPU, 3.7 per H200).  Keep packing CPU slices for seed sweeps; use an H200 per solve only when latency matters.
- Early abort of LPEC re-solves (offline replay, `replay_abort.py`, 1104 rounds / 226 accepted from 321 runs): re-solves are
  62% of run time, rejected ones 49%, but accepted rounds become tau-better late (median 192 its, max 981; up to 564 s).  Best
  safe-ish rule (fixed 600 its) keeps 216/226 and saves 1.2%; any rule saving >= 10% loses >= 25% of accepted rounds.  Not
  recommended.
- `--lpec-par 1` (KJ1p1): 15/20 = KJ1, total iterations -14%, rounds/run 2.05 vs 2.55 -> better on crowded CPU slices.
  H200 3-seed check mixed.
- `--lpec-start fine` (KJ1f): 15/20, iterations -4%.  Neutral.
- Profile: IP phase ~60% of wall time on a dedicated slice (T.ip 613 of 1030 s; lin 101, fwd 118, true 70); per-IP-iteration
  breakdown not done.  Export cache aware of patches: not done (saves ~1 min startup per run).

**Capsule vs cube: what is it, if not roundness?** (user request after the stop point; task variants in `bench_tasks.py`,
witnesses certified with `scripts/cert_mech.py`; push test and first-contact analysis in `scripts/mech_capsule.py`,
`results/mh/mech_o*.jsonl`.)

Offline:
- O3 wrist floor: no cube or capsule plan comes within 16 mm of the wrist's z floor -> the missing joint limit in the lifted
  law (no FULLLAW) plays no role.
- O1 first contact: cube smoothness misses (JK) first touch the side face 17-20 mm above the centre (top 5-8 mm of the face),
  then the cube tilts 7-15 deg; 17/20 end one-sided (B-side).  Capsule (CJK): first touch 4-9 mm above centre, tilt 0.5-4 deg.
- O2 one-sided push (true law, scripted): cube slides 25 mm flat; capsule slides, rocks 6-13 deg and recovers, yaws 25 deg.
- O4 barrier: the capsule's B-side stalls are as high-barrier as the cube's (200-2500): the capsule avoids stalls, it does
  not escape them more easily.

One-factor variants (smoothness kappa 0.01 / no term, 20 seeds):

| Object (pads see) | Height of grasp centre | Table support | kappa 0.01 | no term |
|---|---|---|---|---|
| cube (flat) | 2.5 cm | box face | 1 (JK) | 0 (B0) |
| tall box 5x5x8 (flat) | 4 cm | box face | 0 (TBk) | 0 (TBn) |
| cube on wide pedestal (flat) | 4 cm | corners on pedestal | 0 (CRWk) | 0/19 (CRWn) |
| cube rocking on 2 mm feet (flat) | 2.5 cm | narrow feet + backstop | 0 (CKk) | 2 (CKn) |
| rounded cube g 1 = sphere | 2.5 cm | box face | 3 (RJ) | 7 (RB) |
| rounded cube, cylinder | 2.5 cm | box face | 2 (RJc) | 3 (RBc) |
| capsule shrunk to cube height (sphere) | 2.5 cm | narrow feet | 5 (CLk) | 8 (CLn) |
| tall box rounded g 1 = capsule shape | 4 cm | box face | 7 (TBRk) | 3 (TBRn) |
| capsule on wide feet, friction 0.8 | 4 cm | wide feet | 7 (CWk) | 4 (CWn) |
| capsule | 4 cm | narrow feet | 14 (CJK) | 6 (CB0) |

Reading (rounded-judge rows solve the rounded task, the real geometry for the capsule rows):
1. Height alone does nothing for a flat box (tall box 0, raised cube 0), and rocking support alone does nothing either.
2. Roundness alone, at cube height, works only WITHOUT smoothness (sphere 7, low capsule 8); smoothness hurts it.
3. With smoothness, the solver needs a round object that is TALL: capsule shape on box support 7, capsule on wide feet 7,
   capsule 14.  The capsule's narrow feet roughly double the tall-round result (7 -> 14).
4. Mechanism consistent with O1/O2: the smoothness term slows the wrist, so the pads come down onto the object and make
   first contact while descending.  On a flat top / top edge that contact tips or pins the object (one-sided stall); on a
   tall round object it lands on a curved flank that deflects the pads and rolls the object toward the centre of the jaws
   (and narrow feet let the capsule rock instead of sliding away).  Without smoothness, a low round object is reached at speed
   and the stall does not form.
Not yet tested directly: the descent-path dependence (e.g. the same tall round object with a slower / faster start).
Note: an earlier run of the box variants (`rows_w6*`, `rows_w7*` labels TBJ, TB0, CRJ, CNJ, CWRJ) is INVALID: the variants
were subclasses of an unregistered base, so `register()` never applied the start-relative servo offset and at-rest goal
(all-zero controls then drove the wrist toward the floor at the origin first).  Those runs solved far more often (e.g. TBJ
7/15, CWRJ 6/7): a low initial wrist path makes discovery much easier, which supports point 4.  Fixed by giving each variant
its own `__init__`; all variants re-certified (u_offset present, Qf identical to the cube).

Decisions for the user: (a) FA-7 (closure discovery -> closure-free polish, kappa 0.03, optionally SELECT=robust) is the
best cube pipeline (35/40) but keeps the closure cost in phase 1; (b) A and B are stopped by their gates; (c) the capsule
mechanism points at the descent / first-contact geometry, which a model-level change would have to address (e.g. contact
smoothing that blurs flat tops and top edges, not the whole shape).


### 2026-11-25 evening: outer dome (geometry smoothing that contains the true box) -- steps 1-2, NO-GO

Design (`round_patch.py` ROUND_MODE=dome; also `fat` = box dilated by g*min(h), not run): planning shape = smooth union
(polynomial smin, blend DOME_K 0.5 x rd) of the TRUE box and a sphere of radius rd = g*min(hx,hy) centred on the top face;
contains the true box; side faces exact below the blend (3 mm outward bulge just under the top edge); g 1 = 2.5 cm dome.
Tests and probes: `scripts/dome_probe.py`, rows `results/mh/dome_deflect.jsonl`, `results/mh/dome_replay.jsonl`.

Step 1 (units) PASS: collider = numpy SDF to 1e-10; 0/3000 points where the dome cuts the box; apex 2.5 cm above the top;
finite derivatives; lifted = true_step (0); judge untouched with ROUND_GJ 0; witness solves in the domed model at every
sigma (g 0.5, 1).  Note: far from the box the blended SDF reads up to 2 mm less than the box SDF (far-field tail only).

Step 2 (go/no-go, criteria fixed before the runs) FAIL:
- (a) deflection map (symmetric descent, jaws at half-opening h + delta, 3 seeds): straddle reached for delta >= -3 mm on
  the sharp cube, -3 mm on the domed cube (no change), -6 mm on the capsule; delta -10 / -15 mm stay on top for all three.
  Criterion (>= half of the top-landing descents straddle on the dome) not met: 0/9.  The capsule itself deflects only
  within ~6 mm of its flank.
- (b) replay of the 20 JK cube misses in the domed law: first contact on the top/dome 9/15 vs 7/16 sharp; median tilt after
  first contact 5.5 vs 7.1 deg (not halved); several replays end worse (the dome blocks the old descent).

Reading: a dome on top does not reproduce the capsule's behaviour, and the capsule's own deflection range is small, so
"descending pads are deflected off a curved top" explains little of the capsule's 14/20.  The first-contact story from O1
(contact high on the face, tipping) still stands as a description of the cube misses, but smoothing the top does not
change it.  Step 3 (solves) not run.

### 2026-11-25 evening: starting-motion diagnostic + the invalid box-variant runs explained

Diagnostic (`results/mh/rows_w10.jsonl`, batch jobs via `scripts/batch_queue.sh`; ice-cpu was ~95% full, only 7-core gaps):
correct task (start-relative servos, at-rest goal), only the initial plan changed: `--from-us` a constant command that drops
the wrist straight down to its floor at the start xy with the jaws closed (`results/mh/inits_low/`), i.e. the motion the
invalid runs started from.  20 seeds.

| | default start, kappa 0.01 | default, no term | low start, kappa 0.01 | low start, no term |
|---|---|---|---|---|
| cube | 1 (JK) | 0/19 (B0) | 0 (LOWk) | 0 (LOWn) |
| capsule | 14 (CJK) | 6 (CB0) | 13/19 (CLOWk) | 3/19 (CLOWn) |

The starting motion makes no difference for either object.

Invalid box-variant runs (`rows_w6*`, `rows_w7*`): their 24 "solves" (TBJ, TB0, CRJ, CNJ, CWRJ) re-scored offline (plans
from the slice archives, controls converted to the start-relative convention, true law): all 24 reproduce under the
pose-only metric they were judged with, NONE passes the at-rest metric -- final cube speed median 1.0 m/s.  They were
throws through the goal pose.  The missing at-rest goal, not the start, explains them; the "descent path" reading in the
capsule section above is withdrawn.

### 2026-11-25 evening: contact development, capsule (CJK 14/20) vs rounded tall box (TBRk 7/20)

Same shape for the pads (capsule r 2.5 cm, half-length 1.5 cm); capsule on narrow feet vs box-face support.  Each plan rolled
out under its own judge (`scripts/contact_compare.py`, `results/mh/contact_compare.jsonl`; all 40 metrics reproduce the rows).
Medians:

| | first touch step | first-touch height rel. centre | one-sided steps before straddle | tilt during one-sided | straddle held |
|---|---|---|---|---|---|
| capsule, solved (14) | 20 | -6 mm (normal horizontal) | 0 | 0.3 deg | 95% |
| capsule, missed (6: 3 never touch, 1 one-sided, 2 lost) | 15 | +27 mm (on the upper cap) | 16 | 11 deg | 45% |
| rounded tall box, solved (7) | 28 | -2 mm | 0 | 0.2 deg | 90% |
| rounded tall box, missed (13: 8 one-sided, 3 lost, 2 never touch) | 31 | +18 mm | 18 | 18 deg | 18% |

- Every solve on both objects is a SIMULTANEOUS arrival: both pads reach the object in the same step, at mid-height, with
  horizontal normals; there is no one-sided phase to escape.  Every one-sided start (first touch high on the cap) ends as a
  miss on both objects; during it the object is not pushed toward the far pad (median ~0 mm) and tilts 11-18 deg.
- So the capsule does not recover from bad contacts better; the planner simply produces a straddled arrival twice as often.
- The capsule's plans reach the object about half a second earlier (step 20 vs 28-31).  The pads see identical geometry,
  so the difference must come from how the object behaves in the planning model (support / inertia under the smoothed law)
  rather than from the contact geometry.  Not yet isolated.

### 2026-11-25 evening: far-field response probe (planning model), capsule vs capsule-on-wide-feet vs rounded tall box vs cube

`scripts/far_probe.py`, `results/mh/far_probe.jsonl`.  Planning model (LMS_KW, far-field margin 1 cm) at smoothing mult 1 /
0.1 / 0.01; robot holding still; pads at a gap from the object (both sides at mid-height, or one pad 20 mm above centre);
one planning step and its Jacobian w.r.t. the controls; baseline with pads 10 cm away subtracted; median of 3 seeds.

- Range: the object's response to the controls is nonzero only within ~5 mm of contact at mult 1 and ~2 mm at 0.1 / 0.01
  (exactly 0 at >= 10 mm: the far-field margin).  There is no long-range planning signal for any object.
- Within that range the ordering is the same for every pose and level: capsule > capsule on wide feet > rounded tall box
  > cube.  Tilt-rate gradient w.r.t. the wrist command (both pads 2 mm off, mult 1): 55 / 29 / 16 / 10; one pad touching
  high, mult 0.1: 20 / 8.5 / 4.5 / 3.7; velocity gradients ordered the same with smaller ratios (3.1 / 2.1 / 1.6 / 1.3).
- Solve rates with smoothness: 14 / 7 / 7 / 1.  Narrow feet account for about half of the capsule's larger response
  (capsule -> wide feet: x0.5); the body (capsule vs box mass distribution under the same contact shape) for the rest
  (wide-feet capsule ~2x the rounded tall box).
Reading (correlational): the planner gets a stronger near-contact signal of how the object will move -- mainly its tilt --
from the capsule, through its compliant support and its mass distribution, not through the contact geometry.  This is
consistent with all three geometry smoothings failing, and with object viscosity (which damps the response) failing.
A causal test would be a planning-only change that increases the object's near-contact responsiveness (e.g. lower
rotational inertia or a softer support in the planning model only), removed for the judge.

### 2026-11-25 night: planning-only responsiveness on the TRUE cube (`scripts/support_patch.py`) -- negative

PLAN_INERTIA (free-body rotational inertia x s in planning models) and PLAN_MODEL (planning model built from another
registered task with the same joints, here GripperCubeNarrowLift: cube on 4 narrow feet, box face off the table); judge =
true cube (bit-identical, checked; witness solves in both planning models; rest drift 0.1 mm).

Probe (`far_probe.jsonl`, cube with the patch): inertia x0.25 and x0.1 leave the near-contact response unchanged (tilt
gradient 10.3 vs 10.2: a flat-resting cube tilts only by lifting an edge); narrow-feet planning raises it to capsule level
(43 vs capsule 55, wide-feet capsule 29; one pad high: 65 vs 49).

Solves (`results/mh/rows_w11.jsonl`): SNk (narrow-feet planning, kappa 0.01) 0/20, SNn (no term) 0/20; control I25k
(inertia x0.25, response unchanged) 2/20 (= JK 1/20).  The planner does not solve even its own narrow-feet model (0/20 with
planning metric < 0.01; median 0.66, worse than the true 0.59; plan-vs-true end-state gap 0.45-0.5): in that model the
cube is knocked over.  Together with the true rocking cube (CKk 0/20), raising near-contact responsiveness alone does not
produce discovery; the capsule's response correlates with its solve rate but this form of it is not sufficient.

### 2026-11-25 night: capsule vs cube mechanism from instrumented solver iterates (`../handoff_2026-11-25_mech/`)

Method: `scripts/lfddp_v_dump.py` = `lfddp_v_bench.py` + a dump of every lifted-IP read-out iterate and LFDDP iterate (launcher
`plfv_dump.py`, `LFV=dump DUMP=<path with {seed}>.pkl`; `SEEDS=a,b,c` runs a seed list; nothing else changed: capsule seed 3
reproduces the stored CB0 row to all digits).  Analysis: `census.py` / `show_census.sh` (class of the pose the exploration hands
to LFDDP: FAR / ONE jaw near / SAME side / STRAD = both jaws within 6 mm with opposed normals), `an_pose.py`, `an_push.py`,
`an_full.py`, `fig_topview.py` (figures `results/fig_topview_seed3.png`, `fig_topview_h1.png`, `fig_topview_fix.png`), `rows.py`.
New task variants in `scripts/mech_tasks.py` (registered through `bench_tasks.register`, `bench_tasks.py` untouched).  All runs CPU,
seeds 0-19, no cost term unless noted.  "Round 0" = first exploration + at most 60-100 LFDDP iterations, no cycles, no LPEC
(`--vcycle 0 --cycle 0 --lpec 0 --budget 60`): it measures discovery, not the final solve rate.

1. Where the capsule is solved.  The lifted-IP exploration itself never moves the object.  The true law first responds in the
   LFDDP stage that follows, and only if the exploration hands over a straddle; then LFDDP pinches and lifts within ~5 iterations
   (capsule s3: true metric 0.64 -> 0.38 -> 0.25 -> 0.15 -> 0.07).  The lift is by friction on the cylinder part (the lower cap
   carries < 10% of the vertical force): no wedging under the capsule.
2. What the exploration does.  Each pad is drawn to its own nearest point of the object, so both jaws first converge on the
   object's NEAR side (jaws closing).  On the capsule the two pads then slide around the round surface to opposite sides while the
   jaws re-open (30-80 IP iterations).  Along this slide the net horizontal pad force on the object stays <= 0.09 N while the summed
   pad force grows 0.02 -> 0.37 N (push fraction 0.90 -> 0.17, `an_push.py`).  On the cube the pads stop in front of the near
   face: push fraction stays 0.9, summed force <= 0.1 N.  A flat face gives no gradient for moving the pads apart, because the
   contact normal does not change along it.
3. Census, round 0:

   | Arm | exploration reached a straddle | handed off a straddle | lifted (r < 0.3) | solved |
   |---|---|---|---|---|
   | Capsule, baseline rule (H0) | 8/20 | 4/20 | 4/20 | 3 |
   | Capsule, `--ip-stall 80` (H1) | 17/20 | 13/20 | 12/20 | 9 |
   | Cube, `--ip-stall 80 --handoff-from iterate` (C2) | 0/20 (18 one jaw, 2 same face) | 0 | 0 | 0 |
   | Cube laterally centred in front of the gripper (GripperCubeLiftY0; Z0 baseline rule, Z1 no stall) | 0/5 | 0 | 0/8 | 0 |
   | Cube, jaw-command weight 100 (GripperCubeLiftRJ100: jaws stay open) | 0/7 | 0 | 0/7 | 0 |
   | Cube, inner-cylinder SHAPE in planning + rounded judge, exploration 160 (A1, `ROUND_MODE=cyl`) | 10/12 | 5/12 | 6/15 | 6 (rounded task) |
   | Cube, outer-cylinder SHAPE (A2, new `ROUND_MODE=ocyl`) | - | - | 2/12 | 2 (rounded task) |
   | Cube, cylinder NORMALS only, true gaps, true judge, exploration 160 (N1, new `ROUND_MODE=ncyl`) | 6/20 | 3/20 | 1/20 | 0 |
   | Cube, radial NORMALS only (`ROUND_MODE=normal` = FA-3), true judge, exploration 240 (N2, seeds 0-39, 33 done) | 12/32 | 10/32 | 7/33 | 4/33 (TRUE cube: s3, 7, 11, 20) |
   | same with the baseline 20-iteration stall (N2b) | 0/19 | 0 | 1/19 | 0 |

4. The solver rule that hid most of this.  The FIRST exploration ends 20 IP iterations after the last true-law improvement
   (`--ip-stall 20`; the stall guard applies only to cycle excursions) and hands over the true-law incumbent, which before any real
   contact is the do-nothing plan or an early graze.  Baseline capsule solves are therefore the seeds whose slide is short: by
   lateral offset of the object along the jaw axis, CB0 + CB0c solve 9/13 (y <= 6.8 cm), 2/15 (mid), 0/12 (y >= 9.1 cm); with
   `--ip-stall 80` seeds at 9.4 and 10.9 cm solve too.  With the smoothness term the capsule's extra solves come from later
   stall-guarded 80-iteration coarse excursions (instrumented CJK s9: first exploration and ladder one-sided, fidelity-cycle IP at
   sig 1 reaches the straddle and lifts, r 0.63 -> 0.12 -> 0.0002).  NOTE: `--ip-stall 80` also lengthens every later excursion and
   eats the iteration budget in the full solver (closure + `--ip-stall 80`, K03s: 0/4, all 0.638): the change wanted is a stall guard
   for the first exploration only, plus handing off the iterate when the true law has not responded.
5. Shape rounding re-read.  With enough exploration the cylinder-rounded cube behaves like the capsule (A1 6/15 vs RBc 3/20 under
   the old rule), but its plans knock the true cube (3 of 3 checked: cube shifted 50-80 mm, pads at the true corners), also for the
   outer cylinder (the soft planning cylinder is penetrated; A2 s10 shift 54 mm).  Normal-only rounding has no such transfer step:
   N2 plans are judged by the true law throughout.  N2 = the FA-3 arm that scored 0/20 above; the difference is only the
   exploration length (its straddles form at IP iterations 140-195).  Two-phase check: unmodified solver `--from-us` the N1 plans
   (N1h) 2/5.
   Status 22:12 of the follow-up arms (TRUE cube, true judge): N2f (N2 with cycles, `--lpec 0`) 2/7; N2k (N2 + kappa 0.01, round 0) 3/18
   solved, 4 lifted; N3 (exploration 400, round 0) 0/6 solved, 1 lifted; N2g5 (weight 0.5) 0/10.  Seeds 0-19 solved by at least one
   normal-rounding arm: 3, 7, 8, 10, 11, 15, 18.  Reading: the path now exists on the true cube, but each arm finds it in only
   12-30% of seeds; the slide along a flat face is 3-5x slower than on the capsule and many runs end with the pads on adjacent faces.
   Status 22:19: N2 round 0 on seeds 0-38: 4/39 solved, 9/39 lifted; N2k 3/20 solved, 4 lifted; N2f 2/8 solved, 3 lifted; N3 0/10
   solved, 3 lifted (s7 0.012, s6 0.051, s3 0.131); N2g5 0/15 (stopped).
   Final 22:41 (all allocations released): N2 round 0 4/40 solved, 9/40 lifted; N2f 4/15 solved (s2, 7, 11, 18), 6 lifted;
   N3 0/20 solved, 5 lifted; N2k 3/20 solved, 4 lifted.  Next-step plan: `../handoff_2026-11-25_mech/HANDOFF_curvature_and_patience.md`.
6. Open at the time of writing (runs in `../handoff_2026-11-25_mech/results/en/`, summarize with `scripts/rows.py results/en/logs`):
   N3 = N2 with exploration 400; N2f = N2 with cycles (`--lpec 0`); N2k = N2 + kappa 0.01; N2g5 = half weight; N2 on seeds 20-39.
   Not done: a level-coupled weight (radial normals at coarse levels only), the old-example gate for the first-exploration stall
   guard and for normal rounding, closure + first-exploration stall guard.
