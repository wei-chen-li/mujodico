# HANDOFF: the lifting stack after E0 — friction lifting, consistency-row form, twin-object model (2026-11-30)

For: the session that builds and tests this, and the user. You know the PLF-V backbone and the handoff folders. You were not in the
conversation that produced this plan.
Status: **plan only. Nothing here is implemented or run.** Every expectation is reasoning or code reading, not a result.
Folder: `mujodico/docs/handoff_2026-11-30_liftstack/` (create `scripts/`, `results/` and `NOTES.md` here).
Read first: `handoff_2026-11-30_lift/HANDOFF_E0_results.md` (why contact-location lifting failed its gate).

## 0. Summary

**Question (user, 2026-11-30).** After the contact-location probe failed, which liftings and continuations could still improve
the landscape for cube stacking and the hard Allegro tasks (pen, eraser, brush, spatula), and how do we find out cheaply?

**The stack under test.** Three schemes that can be combined, plus two validity items they depend on.

| label | what it is | where it acts | off setting |
|---|---|---|---|
| `FRIC` | lifted friction redistribution: the split of a contact's force inside its cone is freed, up to a fraction `rho` of the normal load | lifted-IP explorations only | `rho = 0` |
| `ROW` | the consistency row `cf = law(x, u)` written in log or gap units instead of force units | lifted-IP explorations only | `p = 1` |
| `TWIN` | planning model with two copies of each object that differ in mass, friction, pose (or support), one robot, averaged cost | planning model (exploration and / or polish) | one copy |
| `TGATE` | validity: no friction on a contact that is not touching | true law and planning law | off |
| `LEDGER` | validity: per-step energy audit of free bodies | audit of every result | audit only |

**Position.**
1. `FRIC` and `TWIN` target the two measured gaps: a grasp has no first-order value (E0 M1, M2), and honest solutions are
   knife-edge (0/15 lift solves survive dt/2).
2. `ROW` targets the slow approach (gaps close ~5 um per IP iteration). It changes every task, so it must pass the old-example gate.
3. **New code reading that changes the design (section 1.2):** the hard tasks use pyramidal cones, and each pyramid edge is solved
   as an independent normal-type contact. Tangential speed therefore enters the predicted gap of an edge. This may explain
   hover-and-yank plans and the launches. E0-b tests it before anything else, because it decides how `FRIC` is built and whether
   the baselines are measuring physics.
4. My prior: `TWIN` as a polish is the most likely to pay (conversion). `FRIC` is plausible for lift and Allegro pinch.
   Nothing here is argued to dissolve the stack push basin; `TWIN` with a support spread is the one arm aimed at it.

**Plan in one paragraph.** E0 is five offline probes on stored data (1-1.5 days, no solver change); each one gates a scheme.
E1 builds the schemes that passed and checks exactness at the off setting. E2 is the gate and the cube census. E3 is the cube
full solve and robustness. E4 Allegro, E5 stack, E6 tools run only for schemes and families that passed. E7 is the ablation
that answers "is the stack useful". Sections 5 and 6 say what to change for each failure signature and what to fall back to.

**Corrections to what I told the user in chat (2026-11-30).**
- I described friction as `mu * gamma_n * v / sqrt(v^2 + eps^2)` with `eps = 1 mm/s`. That is the **elliptic** law
  (`_STICTION_TOL`, `mjx/_src/solver_sap.py:53`, used at lines 142, 333). The gripper and Allegro bench tasks are pyramidal
  (`bench_tasks.py:380`: "4 per condim-3 contact"). The "stiction width as a fidelity axis" idea does not apply to them and is dropped.
- "Make the servo implicit" is not a fix: the SAP path already subtracts `dt * deriv_smooth_vel` from the mass matrix
  (`solver_sap.py:504`), which includes the position-gain term.

## 1. Analysis behind the design

### 1.1 Evidence each scheme rests on

| measured fact | source | scheme |
|---|---|---|
| With controls frozen, an opposed pair within reach is worth 4-9%; every large gain is one unilateral force | `HANDOFF_E0_results.md` M1, M2 | `FRIC` |
| A grasp is a cross term (close x lift) with ~0 first-order gradient until complete; cost is flat in grip force until slip | `HANDOFF_bench.md` cube-lift diagnosis | `FRIC` |
| 155/160 first explorations straddle, yet misses never move the true metric: plans hover ~1 mm and yank in the last 4 stages | `HANDOFF_collapse_and_restoration.md` | `TGATE`, `TWIN` |
| Launch step: table corners carry 2.4 N each while a pad at +0.9 mm (not touching) carries 3.4 N; 2 substeps remove it; more solver iterations make it worse | `handoff_2026-11-29_pace/NOTES.md` section 9 | `TGATE` |
| All dt-0.05 gripper solves are fragile: 0/15 at dt/2; a 5 mm grip change breaks 14/14; the scripted witness survives dt/4 | same, 04:45-05:35 | `TWIN` |
| Selection cannot create robustness: robust selection, in-loop fine judge, `TRUE_SUB` selection all fail or hurt | `HANDOFF_model_homotopy.md` D; pace NOTES 13:42 | `TWIN` |
| First exploration is a barrier-driven drift: gaps close ~5 um per iteration, slides take 110-380 iterations, inertia correction 100-200 every iteration | `HANDOFF_curvature_and_patience.md` section 15 | `ROW` |
| Accepted LFDDP steps sit at the grid minimum 0.03 in 21% of cases | `HANDOFF_ladder_search.md` statistics | `ROW` (weak) |

### 1.2 Code facts (read 2026-11-30; verify line numbers before relying on them)

- **Consistency row is in force units:** `stage_equality = cf - step1(x, u, ...)` (`trajopt/_src/transcriptions.py:197`).
  `step1` is the SAP solve's `efc_force` at the contact rows.
- **Pyramidal lifting:** 4 edge forces per condim-3 contact, each with bound `>= 0` (barrier). No cone inequality is needed.
- **Elliptic lifting already exists:** `[normal, tangent]` per contact, tangents unbounded, cone as
  `normal^2 - |tangent / mu|^2 >= 0` (`transcriptions.py:199-207`). Find out whether any gate task runs it before relying on it.
- **Each pyramid edge is an independent Hunt-Crossley normal constraint:** `_build_constraints` puts `CONTACT_PYRAMIDAL` rows in the
  same list as frictionless contacts (`solver_sap.py:574-613`), with `phi0 = efc_pos` = the contact distance for every edge
  (`constraint.py:521`) and edge velocity `v_e = v_n +- mu v_t`. The law is
  `gamma_e = dt k d relu(-phi0 - T v_e) relu(1/d - v_e)` with `T = dt + tau` (`solver_sap_util.py:123-157`).
- **Consequences of that (reasoning, not measured):**
  - *Sweep force.* An edge is active when `T (v_n +- mu v_t) < -phi0`. A pad at gap `g > 0` with no normal approach gets a
    force along `n + mu t` once it slides faster than `g / (mu T)`: about 2 cm/s at 1 mm and dt 0.05. The force direction is
    inside the cone, but its size is set by the sweep speed, not by compression.
  - *Friction stiffness is independent of load.* In the stick regime the net tangential force is linear in `v_t` with a slope
    of order `2 mu^2 k dt T`, whatever the normal force.
  - The planning law blends velocity terms out beyond `far_field_margin` (0.01), so friction at a distance stops at 1 cm there.
    The true law (margin -1) has no such blend.
- **Stiffness depends on dt:** REFSAFE clamps the contact time constant to `>= 2 dt` (`constraint.py:70`).
- **IP plumbing:** bounds are slack-backed path inequalities with runtime parameters (`cf_shift`, `clear_lb`) in
  `examples/methods/ippas_lifted_multiple_shooting.py:388-407`; `eq_identity_cols = arange(nu, nw)` condenses the lifted forces
  and assumes an identity block (same file, line ~437).
- **Existing pieces to reuse:** `ENS_MU` (a low-friction member in the judge key), `JUDGE_FINE`, `JF_TC`, `VGUARD`, `VG_W`,
  `PB_CLEAN`, `RAMP_MODEL` in `handoff_2026-11-25_mech/scripts/lfddp_v_dump_rs.py`; `gravcomp` is supported in `mjx/_src/passive.py`;
  free-direction contact forces with cone and dissipation prices in `handoff_2026-11-14/followup/scripts/priced_lms.py`.

### 1.3 Why each scheme, in one paragraph

- **`FRIC`.** The lifted formulation already keeps dynamics and cone hard and relaxes only the constitutive law across iterations.
  The law ties the direction and size of friction to slip speed. Freeing the split inside the cone, bounded by a fraction of the
  normal load, gives the solver "this contact could carry the object" as soon as there is load, without a force across a gap.
  The bound `|r| <= rho * load` has a barrier, so wanting friction creates a pull on load, and load pulls the gap closed through
  the normal row. That is a chain of first-order pulls where the law has a cross term.
- **`ROW`.** The far-field law is `cf = eps / gap`, a primal barrier condition. Linearized in force units from a far iterate whose
  lifted force is above the law, the row asks for a gap step of about `cf gap^2 / eps`, which overshoots and is cut. In gap or
  log units the same row is nearly linear in the state. The solution set is unchanged; only the iteration changes.
- **`TWIN`.** A held carry moves two copies of an object that differ in mass and friction the same way. A launch, a flick and a
  hover-and-yank do not. Averaging the cost over the copies turns "robust" from a selection test into a gradient.

## 2. The schemes

### 2.1 `FRIC`: bounded friction redistribution

Per lifted robot-object contact `k` and step `t`, add `r_{k,t}` in R^2 (one per tangent axis; pyramidal case):

```
cf_k - law_k(x, u) - T r_k = 0        T = [[1, -1, 0, 0], [0, 0, 1, -1]]^T   (moves force between opposite edges; sum unchanged)
cf_k >= 0                             unchanged (this is the cone)
rho * sum(cf_k) - |r_k,i| >= 0        slack-backed; rho is a per-phase runtime parameter
```

- `rho = 0` forces `r = 0`: today's problem. `rho = 1` allows any split.
- Arm `FRIC-TUBE`: the three lines above.
- Arm `FRIC-DISS`: adds `delta - f_t,k . v_slip,k >= 0`, where `f_t` is the total tangential force and `v_slip` the relative
  tangential velocity at the contact. Friction may not do more than `delta` of positive work. `delta` has energy units.
- Used only in lifted-IP explorations. LFDDP and the judge run without `r`. The hand-off passes controls only, as today.
- No cost term is added.

### 2.2 `ROW`: consistency row in other units

```
psi_p(cf + c0) - psi_p(law(x, u) + c0) = 0        psi_p(c) = (c^p - 1) / p ;  p = 1 force (today), p = 0 log, p = -1 gap-like
```

- `c0 > 0` is a floor in force units. An edge force is exactly 0 when the edge slides, where `log` and `1/c` are undefined.
  For `c << c0` the row behaves like today's; for `c >> c0` like the new form.
- Used only in lifted-IP explorations. LFDDP eliminates `cf` through `dh/dcf = I` and keeps `p = 1`.

### 2.3 `TWIN`: twin-object planning model

- A task variant built in MJCF: every free object appears twice. Copies do not collide with each other; each collides with the
  robot and the fixtures. With several objects (stack), copy `i` of A collides with copy `i` of B only.
- Members differ by a **spread**: mass (`M`: x1 and x`s_m`), robot-object friction (`MU`: `mu` and `mu / s_mu`), initial pose
  (`POSE`: +-`d` mm, +-`a` deg), support friction (`SUP`: sticky and slippery table). Spread 0 is today's model twice.
- Cost: the task cost on each copy, averaged.
- `TWIN-1`: stage-1 planning model only, through the existing `PLAN_MODEL` / `PLAN_STAGE=2 STAGE2_SIM=1` route.
- `TWIN-P`: polish. Restart from a stored solve (`--from-us`) with the twin as planning model in LFDDP, and a judge key that is
  the worst member, each member being a single-object true-law rollout (extend `ENS_MU` to mass and pose).

### 2.4 Validity items

- **`TGATE`.** Scale the friction coefficient of a contact by `s(dist)`: 1 when touching, 0 beyond a small margin `m_t`
  (start 0.5 mm), applied where the pyramidal rows are built. The edge Jacobian stays a linear map, so SAP stays convex.
  Opt-in; changes the true law, so it needs the user's decision (section 9).
- **`CONE-E`** (alternative to `TGATE`): elliptic cones. `opt.cone` is global, so it changes every contact of the task.
- **`LEDGER`.** For each free body and step: energy gain minus the work the other side of each contact can deliver
  (contact force times the velocity of the robot-side point, times dt) minus gravity work. A large positive residual is energy
  the step created. Reported for every plan in E2-E7.

### 2.5 Open design decisions and what settles each

| | decision | default | settled by |
|---|---|---|---|
| D1 | `FRIC` bound uses the lifted load `sum(cf)` or the law's load | lifted (linear in `w`, no extra SAP solve) | E1, E2 |
| D2 | `FRIC` gated by touching (bound times `s(dist)`) | off at first | E0-a sweep share, E2 friction-at-distance share |
| D3 | `FRIC-TUBE` or `FRIC-DISS` | `TUBE` | E2 positive-work share |
| D4 | `rho` values | 0.25, 0.5, 1 | E2 |
| D5 | `rho` schedule: constant then dropped at hand-off, or shrunk inside the exploration | constant | E2 hand-off class |
| D6 | `FRIC` under pyramidal or elliptic cones | follows the E0-b outcome | E0-b |
| D7 | `ROW` exponent `p` and floor `c0` | `p = 0`, `c0` = the far-field force at the margin | E0-d |
| D8 | `ROW` on all rows or far-field rows only (`gap > margin`) | all | E0-d, gate |
| D9 | `ROW` condensation: diagonal block or condensation off | whichever `ippas.py` allows; see 7.2 | E1 |
| D10 | `TWIN` spread type and size | `M` x2 and `MU` /2 | E0-e |
| D11 | `TWIN` robot load: copies at full mass (robot carries double) or scaled | full mass | E1 witness check |
| D12 | `TWIN` stage: `TWIN-1`, `TWIN-P`, or both | `TWIN-P` first | E3 |

## 3. Hypotheses

Thresholds are fixed here on purpose. Change them only before looking at the corresponding result, and say so in `NOTES.md`.

| | hypothesis | falsified if | tested in |
|---|---|---|---|
| HV1 | A non-touching pad that slides fast enough gets an edge force under the true law (the sweep force) | unit test force below 5% of the object's weight at gap 1 mm, 0.2 m/s | E0-b |
| HV2 | The stored launch steps and hover-and-yank lifts depend on it | with `TGATE` the launch speed drops by less than 5x, and the yank plans still lift | E0-b |
| HV3 | `LEDGER` separates known exploit steps from legitimate solves | step-level AUC below 0.95, or no threshold rejects every known exploit step while keeping all 188 legitimate Allegro solves | E0-c |
| HF1 | In failed straddle / pinch plans the friction capacity is there and unused | in most such plans capacity is below the weight (class NOLOAD) | E0-a |
| HF2 | `FRIC` explorations hand off more plans whose true rollout carries the object | CARRY hand-offs not above baseline by more than 3 of 40 | E2 |
| HF3 | `FRIC` does not add exploits or friction at a distance | `LEDGER` / `VGUARD` rejections up, or more than 20% of `|r|` on non-touching contacts | E2 |
| HF4 | More hand-offs convert to solves on held-out seeds | solves not above baseline by more than 3 of 40 | E3 |
| HR1 | On stored exploration steps the log / gap row has a smaller linearization error on far-field rows | median error not at least 2x lower, or near-contact rows worse by more than 1.5x | E0-d |
| HR2 | `ROW` shortens the approach and passes the gate | median IP iterations to the first feasible straddle not down by 30%, or straddle count down, or any gate loss | E2 |
| HT1 | Member rollouts separate robust from fragile stored plans | AUC of worst-member metric against the dt/2 verdict below 0.75, or a scripted witness fails a member | E0-e |
| HT2 | `TWIN-P` converts fragile solves to pose-robust more often than the current polish | conversion not at least 2x the paired baseline polish | E3 |
| HT3 | `TWIN-1` does not cost discovery | feasible straddles more than 4 of 40 below the same arm without it | E2 |
| HT4 | A support spread yields held carries on the stack | CARRY below 5 of 20 | E5 |
| HC | The survivors combine without interference | the combination is more than 3 of 40 below its best member | E7 |

## 4. Experiments

Run through the debug lane (`handoff_2026-11-30_speed/HANDOFF_SPEED.md`): GPU, all seeds of an arm in one process,
`EXPORT_PATCHED=1`, `census` before `quick` before `full`. Protocol rules: section 8.

### E0. Offline probes (no solver change) — do these first, in this order

**E0-b. Sweep-force test** (`scripts/sweep_test.py`; half a day). Tests HV1, HV2. First because it decides D6 and whether the
baselines are contaminated.
1. Unit test on `GripperCubeLift`: cube at rest on the table; one pad at gap {0.5, 1, 2} mm from a side face; pad velocity purely
   tangential (up) at {0.05, 0.2, 0.6} m/s; one `true_step`. Record edge forces and the cube's velocity change.
   Arms: base; 4 substeps; `TGATE` (as a local patch); elliptic cone.
2. Replay the three isolated launch steps (`handoff_2026-11-29_pace/scripts/step_iso.py`, events E2K3A s1 k54, E2K3L s14 k76,
   E1K3A s4 k75) and one dt-0.025 event with `TGATE`. Add it as a knockout row next to the existing ones.
3. Replay 10 stored lift solves that are fragile at dt/2 (LF1) and 5 FPJMR misses with `TGATE`: does the cube still leave the table?
   Record the share of each plan's object impulse that comes from non-touching contacts.

| outcome | action |
|---|---|
| HV1 and HV2 hold | the sweep force is a model-validity bug. Stop and report to the user (section 9, decision 1). Recommended: adopt `TGATE` in planning and judge, rerun the baselines of section 7, and build `FRIC` on top of it |
| HV1 holds, HV2 does not | the artifact exists but the stored plans do not rely on it. Keep `TGATE` as an opt-in arm in E2; baselines stand |
| HV1 fails | my reading of the edge law is wrong. Re-read `_build_constraints`; drop `TGATE`; go to F7 for the launches |

**E0-a. Friction-capacity census** (`scripts/fric_census.py`; half a day). Tests HF1.
- Inputs: the E0 incumbents of `HANDOFF_E0_results.md` section 1, plus FPJMR misses (seeds 40-79), ABRFS "pinch without lift"
  plans, grasped-stack misses, pen 0.22 / 0.46 clusters, eraser 0.206.
- Per step and robot-object contact, from the true-law rollout of the controls and from the lifted iterate where a dump exists:
  normal load, tangential force, gap, slip velocity.
- Per step: capacity `C` = the largest upward force the loaded contacts could give inside their cones; used `U` = the upward
  force they give; `W` = weight.
- Class per plan: NOLOAD (`C < 0.5 W` throughout), CAP-UNUSED (`C >= W` for 5+ consecutive steps and `U < 0.3 W` there),
  USED-LOST (`U >= W` at some steps, object not held at the end), HELD.
- Also report the sweep share: planned force on contacts with `gap > 0`.

| outcome | action |
|---|---|
| CAP-UNUSED is the largest class of a family | `FRIC` proceeds for that family |
| NOLOAD dominates | `FRIC` rests on the barrier chain only. Run it on the cube census (E2) alone, not on that family, and lower its priority below `TWIN` and `ROW` |
| USED-LOST dominates | the limit is holding, not friction direction: that family goes to `TWIN-P` first |

**E0-c. Ledger validation** (`scripts/ledger.py`; half a day). Tests HV3.
- Positives: the launch steps above, the dt-0.025 launch (BF2A s0), the solid-toast spin step, the hammer blow-up, tool ejections.
- Negatives: all steps of the 188 Allegro solves and near misses (`handoff_2026-11-30b_allegro/results`), the scripted witnesses,
  the 9 LRC robust lifts.
- If HV3 holds, `LEDGER` replaces eyeballing as the exploit count in E2-E7 (still next to `VGUARD=1 VG_W=25`). If not, keep
  `VGUARD`, `VG_W`, `sink_screen.py` and GIFs, and note that exploit rates are lower bounds.

**E0-d. Row-form probe** (`scripts/row_probe.py`; half a day). Tests HR1.
- On stored first-exploration dumps (`DUMP_KINDS=ip`; cube S2 / FPJMR, capsule, one Allegro bar seed), take consecutive iterates
  `z`, `z + alpha d`. For each form `p` in {1, 0, -1} compute, per row, `|r(z + d) - (r(z) + J(z) d)| / |r(z)|`.
- Split rows by gap: far (`> margin`), near, touching. Sweep `c0`.
- This costs one Jacobian-vector product per iterate and form. No solve.

| outcome | action |
|---|---|
| HR1 holds for some `(p, c0)` | `ROW` proceeds with that setting |
| better far, worse near | set D8 to far-field rows only |
| no form is better | drop `ROW`. Record that the slow approach is not a linearization effect; see F4 |

**E0-e. Member-rollout probe** (`scripts/twin_probe.py`; half a day). Tests HT1, picks D10.
- Plans with known dt/2 verdicts: witnesses (QW s0-4), LF1 (15 fragile), LRC (9 robust, 11 not), Allegro BB20N (13 solves,
  10 pose-robust).
- Roll each plan's controls on single-object member models: mass x{0.5, 2}, robot-object friction x0.5, pose +-2 mm / +-3 deg,
  and for the stack plans support friction x{0.2, 5}.
- AUC of the worst-member held metric against the dt/2 verdict, per spread type.

| outcome | action |
|---|---|
| some spread has AUC >= 0.75 and the witnesses pass it | `TWIN` proceeds with that spread |
| witnesses fail a member | the spread is too wide for the task: halve it and repeat |
| no spread separates | member perturbations do not capture what dt/2 tests. `TWIN` would optimize the wrong thing: go to F5 |

**E0 exit.** Post one table to the user: scheme, probe outcome, go / no-go, chosen settings. Wait for decisions 1 and 2 of
section 9 if E0-b found the artifact.

### E1. Plumbing and exactness

Build only what passed. Checks on stored `(x, w)` samples and one seed per gate family:

| scheme | check |
|---|---|
| all | patch loaded and off: rows bit-identical to an unpatched run (values; Jacobians to 1e-13 relative) |
| `FRIC` | `rho = 0`: identical iterates to baseline for 20 IP iterations. Forward-mode vs finite-difference derivatives in `r`. `true_step` and LFDDP never see `r` |
| `FRIC` | every place that slices `w[:, nu:]` as forces is restricted to the `cf` block (7.1) |
| `ROW` | `p = 1`: bit-identical. `p != 1`: same residual zero set (plug in a consistent trajectory, residual < 1e-10) |
| `TWIN` | spread 0: each copy follows the single-object trajectory for the same controls up to the doubled robot load; quantify that difference on a witness |
| `TWIN` | scripted witnesses solve the twin model at the chosen spread (D11). Contact count within 16; GPU memory at the usual `MEMFRAC` |
| `TGATE` | off: bit-identical. On: witnesses still certified at dt, dt/2, dt/4 |

### E2. Gate and cube census

**Gate** (only `ROW` and, if adopted, `TGATE` touch old examples): the 114-row gate of GN2 (`gateN.sh`), pen 2/2, AllegroCube 2/2.
Pass: no loss, median time <= 1.0x.

**Census.** `GripperCubeLift`, seeds 0-19 to steer, then 40-79. Two backbones: plain (gate default) and FPJMR.
Arms, one change each: baseline; `FRIC-TUBE` at three `rho`; `ROW`; `TWIN-1`; `TGATE` if still opt-in.

Metrics, from `DUMP_KINDS=ip` dumps with a `stack_census.py` built on `census.py` and `cx/an_feas.py`:
- Feasible-straddle class at hand-off (FAR / ONE / SAME / STRAD), on feasible iterates only (IP mode 0, `inf_pr < 0.05`).
- **Hand-off carry class**, new: true-law rollout of the hand-off controls; CARRY = object off the table and in contact with both
  pads for 5+ consecutive steps; LIFT-TRANSIENT; NONE. This is the metric `FRIC` is supposed to move.
- IP iterations to the first feasible straddle; share of first explorations entering restoration (baseline 24 of 40 under S2).
- `FRIC`: saturation (share of `|r|` within 5% of its bound), positive-work share (`f_t . v_slip > 0`), friction-at-distance share.
- `LEDGER` / `VGUARD` flags on the hand-off rollout.

Pass lines: HF2, HF3, HR2, HT3 as in section 3. Reference: feasible straddles of 40 are 24 (plain), 34 (jaw-hold),
40 (jaw-hold + light cube).

### E3. Cube lift: solves and robustness (HF4, HT2)

- `fast.sh quick`, seeds 40-79, paired with stored arms; confirm any winner with `full` and a second run.
- Arms: best E2 arm of each surviving scheme on the plain backbone and on FPJMR.
- `TWIN-P`: from the stored FPJMR / LF1 solves, against the existing polish (`JUDGE_FINE=2 JUDGE_FINE_POSE=1 FROM_US=...`) on the
  same plans.
- Report: solves; cube-only pose-robust at dt/2 (`HELD_ROBOT=0`, `JF_TC=1`); time; iterations; guard and ledger rejections.

| reference (seeds 40-79 unless stated) | value |
|---|---|
| S2 | 11/40 |
| FPJMR CPU / GPU full / GPU quick | 34, 33, 31 of 40 |
| robust lifts, best recipe (LRC, dt 0.025, in-loop judge), seeds 40-59 | 9/20 |

Pass: HF4 as stated; robust lifts at least 13/20 for any arm (LRC + 4); HT2 as stated.

### E4. Allegro bar, pen, eraser (families whose E0-a class allows it)

ABRFS recipe (`alg_recipe.sh`, `HOLD_K=5 HELD_SEL=5`, dt 0.02, `VGUARD=1 VG_W=25`), one Allegro job per GPU.
`FRIC` on the four fingertips only. `TWIN` only as `TWIN-P` (contact budget).

| task | baseline | pass |
|---|---|---|
| bar lift `AllegroBBarLift20H` | 13/20 solves, 10/20 pose-robust, 6/20 rest-robust | 16/20 solves, or 13/20 pose-robust, or 9/20 rest-robust |
| pen held `AllegroPenBoardT20H` | 2/20 | 5/20 |
| eraser held `AllegroEraserWipeT20H` | 0/4, all at 0.206 | any seed below 0.1 that passes the screens |

Classify misses with the ABRFS classes (no approach, wrist trap, pinch without lift). `FRIC` is aimed at pinch without lift.
Note that this class also has a servo dead zone (`slack_patch`, `handoff_2026-11-28_r3`); run `FRIC` with and without it.

### E5. Stack (HT4)

1. Grasped stack first (transport isolated): baseline 1-3/10. Arms: `TWIN-P` with `M` + `MU`; `FRIC`.
2. Census with `classify_pace.py` (CARRY / PUSH / NONE by held-while-airborne), seeds 0-19: baseline; `TWIN-1` with `SUP`;
   `TWIN-1` `SUP` + `FRIC`. Held SymH goal, cube-only success.
3. Full solve only if the census passes HT4.

My expectation is a fail at step 2: a sticky table alone removed the push and nothing replaced it (NONE 9/9). The `SUP` twin keeps
a slippery member, so partial progress still pays; that is the only reason to expect a different outcome.

### E6. Tools: spatula, brush (only after E0-b / E0-c are settled)

These families' stored plans are exploits. Run them only with the validity items decided, on `AllegroSpatulaFlipSS*` with
`sink_screen.py`. Start from a grasped-tool variant so only the tool-target step is under test. Pass: one flip or sweep that
passes every screen and the ledger. Otherwise record and stop; do not tune.

### E7. Ablation and scorecard: is the stack useful?

- Factorial over the surviving schemes on cube lift (seeds 40-79) and bar lift (20 seeds): each alone, all pairs, all.
- Then the full stack against the best baseline on every family, held-out seeds.

| family | metric | baseline | "useful" line |
|---|---|---|---|
| cube lift | cube-only pose-robust at dt/2, of 20 | 9 | 13 |
| elevated placement (3.75 cm block) | cube-only robust, of 40 | 6 | 12 |
| stack | CARRY in census, of 20; held solves | 1-3 of 50; 0 | 5; 1 |
| bar lift | pose-robust, of 20 | 10 | 13 |
| pen held | solves, of 20 | 2 | 5 |
| eraser, spatula, brush | screened solves | 0 | 1 |
| old-example gate | rows | 114/114 | 114/114, time <= 1.0x |

**Verdict rule.** The stack is useful for the harder tasks if it meets the line on at least two of {stack, bar lift, pen,
eraser / spatula / brush}, with the gate passing and no rise in ledger or guard rejections. Meeting only the cube-lift and
placement lines means it is a conversion / robustness tool, not a discovery tool; say that. Differences of 2-3 of 20 are noise.

## 5. What to change, by signature

| scheme | signature | reading | change |
|---|---|---|---|
| `FRIC` | `r` stays near 0 | no drive, or the bound is closed because lifted load is ~0 | rescale `r` by `1 / rho`; try D1 = law load; check E0-a class |
| `FRIC` | `r` saturated, friction-at-distance share high | friction on the smoothing tail (E0's M3) | D2 on (gate by touching); restrict `FRIC` to levels at or below x1 |
| `FRIC` | positive-work share high | plans use friction that pushes along the slip | D3 = `FRIC-DISS`, `delta` from 1 mJ down |
| `FRIC` | virtual carry, true rollout NONE | pads do not close when `rho` drops | D5: two-level shrink inside the exploration; hand off only at low saturation. Then F3 |
| `FRIC` | restoration share up | redistribution adds torque on the light cube | cap `rho` at 0.25; pair with `PLAN_INERTIA=10` |
| `ROW` | gate loss on pushers | the force-space overshoot was doing useful work in the first iterations | D8 far-field rows only; or switch `p` after the first true-law response |
| `ROW` | faster approach, same straddle count | approach was not the limit | keep only if the time gain survives the gate; otherwise drop |
| `ROW` | NaN or stalls at sliding edges | `c0` too small | raise `c0` by 10x |
| `TWIN-1` | feasible straddles down | averaged cost blurs the first response | use `TWIN-P` only (F6) |
| `TWIN-P` | planning cost falls, worst member does not | the members disagree about the grasp | halve the spread and ramp it up over restarts |
| `TWIN-P` | robust on members, fragile at dt/2 | members do not span the time error | add the dt/2 judge as a third key (`JUDGE_FINE=2`), selection only |
| `TWIN` | robot stalls under double load | D11 | scale each copy's contact force on the robot by 0.5 through copy masses m/2 with gravity x2 on the copies |
| `TGATE` | witnesses fail | `m_t` too small for the dt | raise `m_t` to the penetration scale at rest |

## 6. Fallbacks

| | when | fallback | note |
|---|---|---|---|
| F1 | `FRIC` has value only through friction at a distance | gate by touching; if no value is left, record that friction direction is not binding and drop `FRIC` | same conclusion E0 reached for location |
| F2 | `FRIC-DISS` too restrictive (`r` unused again) | schedule `delta` with the smoothing level | `delta` is then a third fidelity parameter; keep only if it removes a device (jaw-hold, light cube) |
| F3 | `FRIC` carries do not survive the hand-off | keep a friction margin instead: plan with robot-object `mu / 2` in LFDDP and judge at true `mu` | fix 4 tried this for transport only (2/10); here it is for conversion |
| F4 | `ROW` dropped | per-row fraction-to-boundary on the gap in the IP step | a step rule, not a reformulation; cheap; gate needed |
| F5 | `TWIN` cannot be built (state sizes differ between plan and judge deeper than the `STAGE2_SIM` route handles; contact budget) | alternating members: each LFDDP iteration linearizes a different single-object member with the same state layout (through the `RAMP_MODEL` switch) | no pose spread possible this way |
| F6 | `TWIN-1` hurts discovery | `TWIN-P` only, as a third recipe step after discover and before stabilize | matches the K5 -> K10 experience |
| F7 | `TGATE` falsified, launches remain | substep only the steps `LEDGER` flags, in the CPU judge; pin the contact time constant independent of dt | `TRUE_SUB` everywhere was 0/20 and slow; flag-triggered is the untested part |
| F8 | E0-e finds no separating spread | weight-only planning model: `gravcomp` on the object with inertia kept high, ramped to truth with `RAMP_MODEL` | unifies light cube, `PLAN_INERTIA`, heavy bar; the combined versions regressed at the stage switch, so medium prior |
| F9 | everything negative on the stack | conclude the push basin needs a non-local step. Options, all needing the user's decision: horizon continuation (extend T from the push incumbent), an LPEC-type branch step at the blocking A-B contact | close to windows and combinatorial search, which the user has declined so far |
| F10 | Allegro contact budget exceeded | fingertips only for `FRIC`; `TWIN-P` with one extra copy of the held object only | |

Do not reuse: `virtual_spec` (cost that pulls fingers), free object wrenches (`vfilqr.py`), adhesion, shape rounding, z-heavy
weights, sticky table alone, `SMOOTH_KAPPA` on Allegro, `TRUE_SUB` selection, `LIFT_SUB`. All are recorded negatives.

## 7. Implementation notes

### 7.1 `FRIC` (`scripts/fric_patch.py` + transcription opt-in)
- Module global next to `FACE_FF` in `trajopt/_src/transcriptions.py`; `w = [u, cf, r]`. Add it to the export fingerprint.
- **Everything after `nu` in `w` is assumed to be `cf`.** Restrict `eq_identity_cols` to the `cf` block
  (`ippas_lifted_multiple_shooting.py:~437`) and fix the slices in the drivers (`lfddp_v_dump_rs.py:156, 229` and the hand-off
  code around 813-896). Same hazard list as `handoff_2026-11-30_lift` section 6.3.
- `rho` as a per-phase runtime parameter in `stage_inequality`, next to `cf_shift` and `clear_lb`, so a schedule needs no recompile.
- Map contacts to edge pairs with `_extract_contact_indices` (`cf_index`, `dim`); scope = robot-object pairs as in
  `loc_patch.lifted_pairs`.
- `FRIC-DISS` needs the tangential slip at the contact: edge Jacobians give `J_t = (J_+ - J_-) / (2 mu)`. Use the start-of-step
  velocity first (no extra solve).
- If E0-b moves the tasks to elliptic cones: `r` is added to the tangent components and the existing cone inequality stays.

### 7.2 `ROW`
- A wrapper on `stage_equality`. The `cf` block of its Jacobian is diagonal (`psi'(cf + c0)`), not identity. Check how
  `ippas.py` uses `eq_identity_cols`: if it needs identity, either divide each row by a stop-gradient copy of `psi'(cf + c0)`
  (identity at the current iterate, exact first-order) or run with `condense_contact=False` for the probe arm.
- `step1` returns exact zeros on sliding edges; apply `c0` before `psi`.

### 7.3 `TWIN` (`scripts/twin_tasks.py`)
- Add geoms and contact bits **at compile time**: post-compile `geom_contype` edits are silently ignored.
- Seed-dependent geometry in the model is silently seed 0's (the solver's `update()` swaps only `x0`, goal, costs). Put the
  pose spread in `x0`, not in the model.
- `ICE_MU` is dropped when `PLAN_MODEL` is set: build the `SUP` members' tables into the twin model itself.
- Use `PB_CLEAN=1` with any planning model that causes restoration steps.
- Verify the `PLAN_MODEL` / `PLAN_STAGE` semantics in `plfv_dump.py` and `lfddp_v_dump_rs.py` for a planning model whose state
  is larger than the task's before relying on it. This is the most likely place for `TWIN` to stall (F5).
- Count contacts with `handoff_2026-11-29_pace/scripts/count_contacts.py`; stay at or below 16.

### 7.4 `TGATE`, `LEDGER`
- `TGATE`: scale `c.friction` by `s(c.dist)` in `_efc_contact_pyramidal` (`mjx/_src/constraint.py:503`), behind a static option
  like `contact_far_field_margin`. This is a package edit: it invalidates the export cache; do it when no other session is running.
- `LEDGER`: a post-processing script on true-law rollouts (`true_step` returns the contact forces). No solver change.

### 7.5 Scripts to write
`sweep_test.py`, `fric_census.py`, `ledger.py`, `row_probe.py`, `twin_probe.py` (E0); `fric_patch.py`, `row_patch.py`,
`twin_tasks.py`, `stack_census.py`, `stack_arms.sh` (arms as `fast.sh` lines).

## 8. Protocol rules

- Paired seeds, at least 20 per arm, same device and node type. Steer on seeds 0-19, confirm on held-out seeds.
- Count discovery on real geometry and feasible iterates; count carries on true-law rollouts.
- Every Allegro or tool result: `VGUARD=1 VG_W=25`, `sink_screen.py`, the ledger if validated, and a look at the GIF.
- Gripper placement success is cube-only (user decision, 2026-11-30): run with `HELD_ROBOT=0`. State pose-robust or rest-robust.
- Certify at dt/2 with the contact time constant pinned (`JF_TC=1`).
- Everything is opt-in. Run the old-example gate before proposing any default.
- Read the whole of a handoff, including appended sections, before re-running anything it covers.
- Log each run with label, seeds, env and outcome in `NOTES.md` in this folder.
- Stop and report at any gate that fails with no listed modification left.

## 9. Decisions that are the user's

1. **If E0-b confirms the sweep force:** adopt `TGATE` (or elliptic cones) in the true law. This changes the judge, so every
   baseline in section 7 of the location plan and section 4 here must be rerun, and the gate too. Recommended, because otherwise
   the solver is being selected on an artifact.
2. **Whether a support spread (`SUP`) is acceptable.** It adds no cost term and prescribes no contact, but it does change the
   problem to "work on an unknown table". I read it as within the no-cost-shaping rule; confirm.
3. **`LEDGER` as a path inequality in planning** (later, if E0-c holds): a validity constraint with a threshold in energy units.
4. **F9 options** (horizon continuation, branch step) if the stack stays at zero.

## 10. Time box

E0: 1-1.5 days. E1: 2 days. E2 + E3: 1-2 days of GPU. E4, E5, E6: 1 day each. E7: 1 day.

## 11. First three actions

1. Write `sweep_test.py` and run E0-b parts 1 and 2. Post the result to the user before anything else.
2. Run E0-a, E0-c, E0-d, E0-e in parallel on CPU; post the go / no-go table.
3. On the user's go-ahead, build the schemes that passed (E1), starting with `TWIN-P`, which needs no transcription change.
