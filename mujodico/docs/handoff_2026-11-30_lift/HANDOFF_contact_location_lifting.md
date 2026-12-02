# HANDOFF: lifting contact location (normals and positions) — design, hypotheses, experiments, fallbacks (2026-11-30)

For: the session that builds and tests this. You know the PLF-V backbone and the handoff folders; you were not in the conversation
that produced this plan.
Status: **plan only. Nothing here is implemented or run.** Every expectation below is reasoning, not a result.
Folder: `mujodico/docs/handoff_2026-11-30_lift/` (create `scripts/` and `results/` here).

## 0. Summary

**The question (user, 2026-11-30).** Would a more aggressive lifting help grasping, lifting, and the harder Allegro and long-horizon
tasks? Specifically: also lift the contact normals `n_t` and contact positions `p_t`, tied to the state by an equality:

```
minimize over x, u, gamma, n, p     sum_t l(x_t, u_t) + l_T(x_T)
s.t.   x_{t+1} = f_integrate(x_t, u_t, gamma_t, n_t, p_t)
       gamma_t = f_contact(x_t, u_t, n_t, p_t)
       (n_t, p_t) = f_geometry(x_t)
       gamma_t in F_mu
```

The motivation: the solver should "see" that the cube needs contacts on its sides, or that the toast needs a contact underneath,
and get a gradient toward that, instead of falling into pushes and physics exploits.

**Position taken in this plan.**
1. The motivation matches two mechanisms we have already measured (section 1.1), so the direction is worth testing.
2. The formulation as written is expected to change very little, because a hard equality gives the solver no new search direction
   (section 1.2). It is kept as a control arm, not as the main arm.
3. The main arm lifts a bounded **offset of the contact location** instead, with the bound `eps` as a new fidelity parameter next
   to the smoothing `sigma` (section 2). `eps = 0` is exactly today's model.
4. My prior: plausible gain for cube lift without the current cube-specific devices and for Allegro thumb opposition; uncertain for
   the spatula; low for stack. The first experiment (E0) is an offline probe that tests this per task family before any solver work.

**Plan in one paragraph.** E0 measures, on stored failed plans, how much cost a displaced contact could remove as a function of
how far it is displaced (the "reach-value curve") and whether a local solver can find it. E1 builds the plumbing and checks
exactness. E2 is a discovery census on the cube. E3 is the full cube-lift solve on held-out seeds. E4 (Allegro bar, pen), E5
(spatula) and E6 (stack) run only for families that pass their E0 gate. Each stage has a pass line, a list of what to change for
each failure signature, and a fallback.

**Time box.** E0 + E1: 2 days. E2 + E3: 1 day of GPU. E4-E6: 1 day each. Stop and report at any gate that fails with no listed
modification left.

## 1. Analysis behind the design

### 1.1 What the motivation gets right

| measured mechanism | source | what a free contact location would change |
|---|---|---|
| Each pad is attracted to its **own nearest point** on the object, so both jaws converge on the near side; on flat faces there is no descent path to a straddle | `handoff_2026-11-25_mech` (capsule vs cube), `HANDOFF_collapse_and_restoration.md` | the attraction target becomes an optimized point, not the nearest one |
| At coarse levels the lifted forces can only **push the object away** from the fingers; a lift or pull is not representable, and the smoothed objective is repulsive from far starts | `HANDOFF_bench.md` 5.7 | a force at a side or underside point can lift or pull, and it is a force a real contact could produce |
| MJX reports **one witness per geom pair**, so far faces are unrepresented | `HANDOFF_trust_ratio.md` section 18 | one movable candidate per pair covers them continuously |

The second row is why this is different from the two relaxations that already failed. Free virtual forces on the object
(`vfilqr.py`: juggling exploit, knife-edge stalls) and adhesion (suction from the top) allowed wrenches that **no** contact can
produce, so the end of the homotopy was a different mode. A unilateral force at a displaced surface point is always realizable by
some pad placement, apart from reachability.

### 1.2 Why the formulation as written is expected to do little

- **A1. A hard equality adds no search direction.** The feasible set and its tangent space are unchanged. A Newton-type step
  satisfies the linearized equality, so a variable with an identity column is determined by the others. That is why the IP can
  condense `cf` out exactly (`eq_identity_cols`, `examples/methods/ippas_lifted_multiple_shooting.py:437`). The multiplier on
  `(n,p) = f_geometry(x)` carries `dJ/d(n,p)`, and its pull-back to `x` is the chain-rule term the unlifted gradient already has.
- **Where today's "virtual forces" come from.** Not from `cf` being free. They come from the log barrier on `cf >= 0`, which pushes
  normal forces positive, plus O(1) linearization remainders of a stiff law. `n` and `p` would have no such driver, so they would
  deviate from the geometry only by undirected remainders.
- **A2. The witness map has a bad Jacobian.** On a flat face `dn/dx = 0`, and face-face witnesses jump. The solver can want an
  upward normal, but no linearized state change delivers it.
- **A3. `n` is redundant and badly scaled.** The normal is determined by where the contact sits on the object. Sensitivities to `n`
  and `p` scale with `gamma`, so they vanish where there is no force.

Consequence for the design: the lifted geometry needs **slack** (a relaxation with its own homotopy parameter), and the slack should
sit **upstream** of the nonsmooth witness map so the relaxed quantity stays smooth in the state.

### 1.3 A caution that shapes the experiments

Freeing the contact location does not remove gradient plateaus. A virtual contact on the top face of the cube gains nothing from
sliding toward an edge until it is past the edge, exactly as a real pad does. So "a better location exists within reach" and "a
local solver finds it" are separate hypotheses (H1a, H1b), and E0 measures both.

## 2. The scheme

### 2.1 Main arm: bounded contact-location offset (`LOC-TUBE`)

For each lifted pair `k` (default scope: robot geom vs movable-object geom), add a per-step variable `delta_{k,t}` in R^3:

```
(n, p, phi)_{k,t} = g_k( r_k(x_t) + delta_{k,t} )     substituted into f_contact and f_integrate, not a constraint
|delta_{k,t}| <= eps                                   bounds (slack-backed inequalities in the IP, so they get a barrier)
```

- `r_k(x)`: position of the robot-side geom of pair `k`. Smooth kinematics.
- `g_k`: the existing collider, unchanged. Gap, normal and point stay mutually consistent because they come from one evaluation.
- `eps`: the reach of the relaxation. `eps = 0` is today's problem. `sigma` lets a force act at a distance along the normal;
  `eps` lets it act at a displaced location.
- No cost term is added. This respects the standing rule against reach or contact-prescribing costs.
- The relation to the user's formulation: it is `(n,p) = f_geometry(x)` with the equality relaxed, and the relaxation applied to
  the collider's input instead of its output.

Where it lives in the solver: **only in lifted-IP explorations** (first exploration and fidelity-cycle excursions). LFDDP and the
true-law judge use the model without `delta`. The hand-off passes controls only, as today.

How the real pad is supposed to follow: while `delta` is interior, the real pad feels almost no pull (the optimum over `delta` does
not depend on where the pad is). The pull appears when `delta` saturates its bound, so the `eps` schedule is what drags the pad.
This is hypothesis H3 and the most likely failure point.

### 2.2 Control arms

| label | what it is | why it is in the plan |
|---|---|---|
| `LOC-EQ` | the user's formulation literally: lifted `(n, p)` per pair, equality to the witness map, identity columns | tests A1. Predicted: no change beyond noise |
| `LOC-TELE` | a planning-model variant only: each pad carries a small sphere on three prismatic joints with range `+-eps` and its own actuators ("telescoping pad"). No solver or collider change | separates "extra local reach with dynamics" from "lifted location". Also the cheapest thing to build, and the fallback for time coupling (F4) |

### 2.3 Open design decisions and the experiment that settles each

| | decision | default | settled by |
|---|---|---|---|
| D1 | real contact kept next to the displaced one ("ghost" geom added), or the real geom itself shifted | real + ghost. The real contact keeps non-penetration against the true shape; earlier shape-rounding plans knocked the true cube | E2 |
| D2 | reaction on the robot: ghost geom on the pad's body (contact Jacobian includes the robot), or one-sided | two-sided. One-sided is the "free virtual force" that failed | E1 check, E2 |
| D3 | frame of `delta`: world or object frame | object frame for free bodies | E2 |
| D4 | `eps` values, in units of the object's smallest half-size `h` | 0.5 h, 1 h, 2 h | E0 reach-value curve |
| D5 | `eps` schedule: constant through the exploration then dropped at hand-off, or shrunk inside the exploration | start constant, add 2-level shrink if H3 fails | E2 |
| D6 | scope: robot-object pairs only, or also tool-target pairs (spatula blade vs toast) | robot-object for E2-E4; tool-target added in E5 | E0, E5 |
| D7 | time coupling of `delta`: none (free per step), or rate-limited (needs `delta` as state) | none | jitter metric in E2 |
| D8 | ghost sees the true shape, or a rounded one (`round_patch` `ncorep`, scope = ghost geoms only, blur tied to `eps`) | true shape | E0 plateau indicator, E2 |

## 3. Hypotheses

| | hypothesis | falsified if | tested in |
|---|---|---|---|
| H0 | A hard-equality lift (`LOC-EQ`) does not change discovery | census differs from baseline by more than noise (3 of 40) in either direction | E1b |
| H1a | At failed incumbents, a contact displaced by at most 2 h removes a material share of the remaining cost, and its mode is the intended one (opposed pair on the cube, underside on the toast) | best displaced gain under 20% of the incumbent's cost in most incumbents, or the best mode is an exploit | E0 |
| H1b | A local solve over `delta` from `delta = 0` finds most of that gain | local gain under half of the best multi-start gain in most incumbents (plateau) | E0 |
| H2 | `LOC-TUBE` first explorations reach the intended contact mode in the virtual contacts more often than baseline reaches it in the real ones | virtual-straddle count not above baseline feasible-straddle count | E2 |
| H3 | When `eps` is dropped or shrunk, the real pads end in the intended mode (they follow; the virtual contacts do not retreat) | real feasible straddles at hand-off not above baseline although virtual straddles are | E2 |
| H4 | More intended hand-offs convert into more true-law solves at no higher exploit rate | solve count not above baseline on held-out seeds, or more guard rejections | E3 |
| H5 | `LOC-TUBE` on the plain backbone matches FPJMR without jaw-hold, light planning cube, normal blur and re-projection | more than 3 of 40 below FPJMR on the same seeds | E3 |
| H6 | With tool-target scope, the blade reaches the toast's underside and held-tool tasks move off their start cost | no UNDER hand-off and no cost change on 8 seeds | E5 |
| H7 | From a push incumbent, an excursion with `eps > 0` produces a held carry | CARRY count not above baseline | E6 |

Thresholds are fixed here on purpose. Change them only before looking at the corresponding results, and say so in the log.

## 4. Experiments

Run everything through the debug lane (`handoff_2026-11-30_speed/HANDOFF_SPEED.md`): GPU, all seeds of an arm in one process,
`EXPORT_PATCHED=1`, `census` before `quick` before `full`. Protocol rules are in section 8.

### E0. Offline reach-value probe (CPU, no solver change) — do this first

**Purpose.** Decide per task family whether location freedom is worth building, and at what `eps`. Tests H1a and H1b.

**Needs.** Only the collision offset patch (section 6.1) and a script modelled on
`handoff_2026-11-30b_allegro/scripts/grad_reach.py`, which already differentiates the smoothed rollout in forward mode.

**Inputs** (stored plans and dumps; controls `U` frozen, zero controls where noted):

| family | incumbents |
|---|---|
| cube lift | zero controls; first-exploration hand-offs classed ONE and SAME (S2 census dumps, `handoff_2026-11-25_mech/results/cx`) |
| stack | zero controls; push plans (`handoff_2026-11-29_pace` SHK0 / KHCLF plans) |
| Allegro bar | zero controls; wrist-stall and pinch-without-lift plans (ABRFS misses) |
| spatula flip | zero controls; stalled `AllegroSpatulaFlipSS*` plans; the scripted witness as the reference for the intended mode |
| pen, eraser | the 0.22 / 0.46 pen clusters and the 0.206 eraser stall |

**Measurements**, on the smoothed planning model at smoothing multipliers 10 and 1, with `delta` constant per pair over three time
blocks:

1. Gradient `dJ/d delta` at `delta = 0`.
2. **Reach-value curve** `V(eps)` = fraction of the incumbent's cost removed by the best `delta` with `|delta| <= eps`, for
   `eps` in {0.5, 1, 2, 4} h and unbounded. Two versions: `V_local` from a projected quasi-Newton solve started at `delta = 0`,
   and `V_best` over about 20 random starts. Multi-start is a diagnostic here, not a proposed solver feature.
3. Mode at the best `delta`: opposition of the two normals, vertical component of the normal on the object, which face.
4. Exploit screen at the best `delta`: peak object speed and spin against the `VGUARD` and `VG_W = 25` limits.

**Decisions.**

| outcome | action |
|---|---|
| `V_best(2 h) >= 20%` and intended mode, in at least half of a family's incumbents | family proceeds; pick the smallest `eps` that reaches 80% of `V_best(unbounded)` |
| value appears only at `eps >= 4 h` or unbounded | small-reach version cannot work for this family. Go to F5 (object-centric variant) only after E2-E3 succeed on the cube |
| `V_local < 0.5 V_best` (plateau) | turn D8 on (rounded ghost) and repeat the probe before E2 |
| best mode is an exploit (flick, launch) | the specification or model-validity problem comes first for this family (held goal, guards); do not run it with `LOC-TUBE` yet |
| `V_best` small everywhere | location is not the bottleneck for this family. Drop it and record that; see F6 |

**Cost.** Half a day to write, minutes per plan on CPU.

### E1. Plumbing and exactness

**E1a. Build** `loc_patch.py`, the ghost planning-model variants and the transcription extension (section 6). Checks, all on stored
`(x, w)` samples:

1. Shifted-real-geom mode with `delta = 0`: lifted dynamics and contact law bit-identical to baseline.
2. `true_step` ignores `delta` and has no ghost contacts.
3. Forward-mode vs finite-difference derivatives with respect to `delta`.
4. Contact count within the budget of 16; GPU memory at the usual `MEMFRAC`.
5. Patch loaded but off: one seed per gate family bit-identical to an unpatched run.
6. Ghost force line: record the torque the displaced force puts on the object about its centre, compared with the true contact's.
   The `ncore` to `ncorep` history showed that a few mm of lever on the 100 g cube is enough to push the IP into restoration.

**E1b. `LOC-EQ` control** (H0). Cube-lift census, seeds 0-19, plain backbone vs `LOC-EQ`. Expected: same classes within noise.
Optional if time is short; it is the direct answer to the question as posed and a clean ablation for the paper.

### E2. Cube discovery census (H2, H3; D1, D3, D5, D7)

**Task.** `GripperCubeLift`, plain backbone (the gate default: first-exploration guard, `--ip-guard-tau 0.3`), **without**
jaw-hold, light planning cube, normal blur or re-projection. Seeds 0-19 to steer, then 40-79.

**Arms.** baseline; `LOC-TUBE` at the `eps` from E0 and one value either side; real + ghost vs shifted geom; `LOC-TELE` at the
same `eps`. One change per arm.

**Metrics**, from `DUMP_KINDS=ip` dumps with a `loc_census.py` built on `census.py` and `cx/an_feas.py`:

- **Real class** at hand-off (FAR / ONE / SAME / STRAD), computed from the real pad geometry with `delta` ignored, on feasible
  iterates only (IP mode 0, `inf_pr < 0.05`).
- **Virtual class**: the same classification on the displaced contacts.
- Saturation: fraction of `(k, t)` with `|delta|` within 5% of `eps`.
- Jitter: `|delta_{t+1} - delta_t|` against the pad's relative motion.
- Share of first explorations that enter IP restoration (baseline: 24 of 40 under S2).

**Pass.** Real feasible straddles at least 32 of 40. Reference points: plain baseline 24, jaw-hold 34, jaw-hold + light cube 40.

**If it fails, by signature:**

| signature | reading | change |
|---|---|---|
| virtual STRAD high, real STRAD not | H3 fails: pads do not follow | D5: shrink `eps` in two levels inside the exploration; hand off only when saturation is low. Then F3 |
| `delta` stays near 0 | no drive on the location | check E0's `V_local`; rescale the variable to `delta / eps`; turn D8 on |
| both virtual pads on one face | collapse moved into the virtual contacts | D8 (rounded ghost); object-frame `delta` |
| restoration share up | spurious torque or double contact force | torque-consistent ghost point (as `ncorep`); weight the ghost law so ghost + real do not double the force when they coincide |
| high jitter | per-step freedom is being exploited | D7 via `LOC-TELE` (F4) |
| `LOC-TELE` matches `LOC-TUBE` | lifting adds nothing over extra reach DOFs | prefer `LOC-TELE`: it needs no solver change |

**Cost.** About 8 min startup plus a few minutes of census per arm on a quiet GPU.

### E3. Cube lift, full solve (H4, H5)

`fast.sh quick`, seeds 40-79, paired with the stored arms. Best E2 arm on the plain backbone, and the same arm added to FPJMR.

| reference (seeds 40-79) | solved |
|---|---|
| S2 | 11/40 |
| FPJMR, CPU | 34/40 |
| FPJMR, GPU `full` / `quick` | 33/40, 31/40 |

- **Pass (H4):** at least 28/40 on the plain backbone. **Subsumption (H5):** at least 31/40.
- Also report: dt/2 replay pose-robust rate (must not drop), solve time, iterations, and guard rejections.
- If H2 and H3 passed but H4 fails, the limit is conversion, which is the known remaining cube problem (hover-and-yank plans).
  That is not a failure of the lifting; record it and continue to E4 only if the census gain was large.
- Confirm a winner with `full` and a second run. A 2-3 of 40 difference is noise.

### E4. Allegro bar and pen (families that passed E0)

ABRFS recipe (`alg_recipe.sh`, `HOLD_K=5 HELD_SEL=5`, dt 0.02, `VGUARD=1 VG_W=25`), `quick` lane, one Allegro job per GPU at a
time. Ghosts on the four fingertips only, to stay inside the contact budget.

| task | baseline | pass |
|---|---|---|
| bar lift `AllegroBBarLift20H` | 13/20 solves, 10/20 pose-robust | 16/20 solves or 13/20 pose-robust |
| pen held `AllegroPenBoardT20H` | 2/20 | 5/20 |

Classify misses with the existing ABRFS classes (no approach, wrist trap, pinch without lift). The intended effect is fewer wrist
traps: the thumb's virtual contact on the far side should pull the wrist through the tube bound.

### E5. Spatula flip with tool-target scope (H6)

- Isolate the step under test first: a **grasped-spatula start** variant, so only "blade under toast" has to be discovered. This
  mirrors the earlier grasped-carry isolations. Check `clean_tasks.py` / `tool_tasks.py` for an existing one before building it.
- Task `AllegroSpatulaFlipSS*` (solid toast), `VGUARD=1 VG_W=25`, `sink_screen.py` on every plan. Baseline: 0/8, cost near start.
- New class UNDER: under the true law, a blade-toast contact whose normal on the toast points up (vertical component above 0.5)
  for at least 5 consecutive steps.
- **Pass:** UNDER in at least 2 of 8 hand-offs, and at least one flip that passes the screens.
- Check the scripted witness first for how the blade gets under a toast that is free to slide. If the witness relies on a
  backstop or a fast stroke, the intended mode may need that element in the task.

### E6. Stack and carry (stretch; only if E0 passes for stack)

- Census with `classify_pace.py` (CARRY / PUSH / NONE; classify by held-while-airborne). Baseline: 1-3 carries in 50 seeds.
- Second form, closer to what worked on the pen: restart from stored push plans (`--from-us`) with `eps > 0` in the coarse
  excursion (H7).
- **Pass:** at least 5 of 20 CARRY in either form. Use the held SymH goal and the cube-only success definition (section 8).
- My expectation is a fail here: the push is a legitimate descent direction that removes about 93% of the cost, and a relaxation
  does not remove that basin. E0 on the push plans is the cheap way to find out.

## 5. Fallbacks

| | when | fallback | note |
|---|---|---|---|
| F1 | E0: value exists but is not locally findable, and the rounded ghost (D8) does not fix it | kernel-weighted far-field over a neighbourhood of the nearest point: a law change with no new variables | this generalizes `FACE_FF`, which was negative on PushT and PushBox (yaw-dominated). Low prior; one census only |
| F2 | E2: `delta` unused despite E0 value | raise the far-field level for ghost contacts only, so the ghost force is not negligible when the location matters | `sigma` applied per contact class |
| F3 | E2: virtual mode found, pads do not follow (H3) | measure the tube around the object instead of through it (the around-the-box distance in `face_ff._face_dist`), so shrinking `eps` has a path | boxes only at first |
| F4 | jitter, or time-incoherent virtual contacts | `LOC-TELE`: `delta` becomes real state with actuators and joint range `+-eps`; continuity, two-sided reaction and a physical path come for free; one planning model per `eps` level through the existing `PLAN_MODEL` / `PLAN_STAGE` route | private pad DOFs made jaw collapse worse before; pair with the jaw-hold effort cap |
| F5 | E0: value only at large reach (far starts, underside) | object-centric variant: the virtual contact lives in the object's frame, independent of the robot, with a reach constraint `|R(y) - r(x)| <= eps` shrunk from large to 0 | needs F4-style time coupling and makes unreachable grasps representable. Build only after the small-reach version works on the cube |
| F6 | E0 or E2-E3 negative for a family | conclude that location is not the binding constraint there, and return to the existing lines: conversion (closed-loop read-outs in the first exploration), the terminal-equilibrium condition, the dead-end residual-wrench test, the eraser and pen stall diagnosis | all already proposed in earlier handoffs, none depends on this work |

Two options need the user's decision before any run, because they touch standing preferences:

- **Tracking the virtual contact trajectory at hand-off** (find controls that bring the real pads onto the virtual contacts). This
  is close to a subgoal or reference, which the user has declined so far.
- **A branch step over a few discrete candidate locations** (LPEC-style). This is explicit combinatorial search.

Do not reuse `virtual_spec` (the virtual-wrench homotopy already in `ippas_lifted_multiple_shooting.py`): it works through a cost
that pulls the fingers onto the object, which the user counts as cost shaping.

## 6. Implementation notes

### 6.1 Collision offset patch (`scripts/loc_patch.py`)

- Wrap `mjx._src.collision_driver.collision(m, d)`: before the colliders run, add the offsets to `d.geom_xpos` of the lifted
  geoms. This works for every collider type, unlike `round_patch.py`, which replaces only the (SPHERE, BOX) function.
- Carry `delta` into the step through `d.userdata` (allocated in `mjx/_src/io.py` from `m.nuserdata`). Set `nuserdata` when the
  model is compiled.
- Ghost geoms are duplicates of the pad or fingertip geoms on the same body, colliding only with the scoped objects. Add them and
  their contact bits **at compile time**: post-compile `geom_contype` edits are silently ignored.
- Split planning from judge the way `round_patch.blur_of` does (the static far-field margin marker), or simply never give the
  judge a ghost model.

### 6.2 Transcription (`trajopt/_src/transcriptions.py`)

- Opt-in module global next to `FACE_FF`, with `w = [u, cf, delta]`. `step1` and `step2` write `delta` into `d.userdata` before
  `mjx.forward` / `fwd_position`. `true_step` writes zeros.
- Add the new global to the export fingerprint, as `FACE_FF` is.

### 6.3 Hazards found while reading the code

- **Everything after `nu` in `w` is assumed to be `cf`.** The IP condenses `eq_identity_cols = arange(nu, nw)`
  (`ippas_lifted_multiple_shooting.py:437`) and the drivers slice `w[:, nu:]` as forces (`lfddp_v_dump_rs.py:156, 229`, and the
  hand-off code around lines 813-896). `delta` has no equality row, so restrict the identity columns to the `cf` block and slice
  the hand-off explicitly.
- **Bounds are slack-backed path inequalities** (`ippas_lifted_multiple_shooting.py:388-407`). Make `eps` a per-phase runtime
  parameter in that function, as `clear_lb` and `cf_shift` are, so an `eps` schedule needs no recompile.
- **LFDDP and the judge must be built without `delta`.** The expected route is the existing planning-model split
  (`PLAN_MODEL`, `PLAN_STAGE=2 STAGE2_SIM=1`, as FPJM uses for the light cube). Verify its semantics in `plfv_dump.py` and
  `lfddp_v_dump_rs.py` before relying on it.
- A ghost that coincides with its real geom doubles the contact force. The bit-identity check therefore uses the shifted-geom
  mode, not a ghost model with `eps = 0`.
- Allegro: one job per GPU, `MEMFRAC 0.6`, contact count at most 16.

### 6.4 Scripts to write

`loc_patch.py`, `loc_tasks.py` (ghost and telescoping-pad variants), `loc_probe.py` (E0), `loc_census.py` (E2 metrics),
`loc_arms.sh` (arms as `fast.sh` lines).

## 7. Baselines used above

Re-read the source before quoting any of these outside this document.

| quantity | value | source |
|---|---|---|
| cube lift S2, seeds 0-39 / 40-79 | 20/40, 11/40 | `HANDOFF_collapse_and_restoration.md` |
| cube lift FPJMR, seeds 40-79, CPU / GPU full / GPU quick | 34, 33, 31 of 40 | `HANDOFF_SPEED.md` section 2 |
| feasible first-exploration straddles of 40: baseline / jaw-hold / + light cube | 24, 34, 40 | `HANDOFF_collapse_and_restoration.md` |
| stack carries | 1-3 of 50 seeds | `HANDOFF_SPEED.md` section 5 |
| Allegro bar lift, pen held, spatula flip | 13/20 (10 pose-robust), 2/20, 0/8 | `handoff_2026-11-30b_allegro/HANDOFF.md` section 2 |

## 8. Protocol rules

- Paired seeds, at least 20 per arm, same device and load. Steer on seeds 0-19, confirm on held-out seeds.
- Count discovery on **real** geometry and feasible iterates. A virtual straddle is not a straddle.
- Every Allegro or tool result: `VGUARD=1 VG_W=25`, `sink_screen.py`, and a look at the GIF before it is called a solve.
- Gripper placement success is **cube-only** (user decision, 2026-11-30): held object-pose metric below 0.01 in both the dt and the
  dt/2 rollout; the robot need not be at rest. Run with `HELD_ROBOT=0` (`fpj_range(_x).sh` defaults to 1).
- Allegro robustness claims need the dt/2 replay; say which definition (pose-robust or rest-robust).
- Everything is opt-in. Run the old-example gate before proposing any default.
- Log each run with its label, seeds, env and outcome in `NOTES.md` in this folder.

## 9. Related work to check before writing this up

From memory; verify titles and claims before citing.

- Mordatch, Popovic, Todorov, contact-invariant optimization for hand manipulation: contact points on the object as auxiliary
  variables with soft consistency penalties.
- Toussaint, Ha, Driess, force-based sequential manipulation planning: a "point of attack" decision variable per contact.
- Le Cleac'h et al., single-level differentiable contact simulation, and Tracy, Howell, Manchester, DCOL: collision detection
  written as an optimization whose optimality conditions are embedded in the contact problem, which smooths the witness map.
- Albersmeyer and Diehl, the lifted Newton method: why lifting changes the iteration but not the solution set.

## 10. First three actions

1. Write `loc_patch.py` in shifted-geom mode and pass check 1 of E1a.
2. Write `loc_probe.py` and run E0 on the cube, stack and spatula incumbents. Post the reach-value table to the user.
3. On the user's go-ahead for the families that passed, build the ghost model and run E2.
