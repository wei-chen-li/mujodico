# HANDOFF: relax, round, polish (R2P) — a moment-relaxation front end for contact discovery (2026-12-01)

Status: **plan only. Nothing in this document has been implemented or run.** Every expectation below is reasoning
from earlier results or from reading code. Numbers marked "estimate" are mine and unmeasured.

Folder: `mujodico/docs/handoff_2026-12-01_pop/` (create `scripts/`, `results/`, `NOTES.md` as work starts).
Read first: `../handoff_2026-11-30_liftstack/NOTES.md` (honest-law baselines), `../handoff_2026-11-30_speed/HANDOFF_SPEED.md`
(how to run), and in the polynomial-optimization repo `/storage/ice1/5/3/gchou3/tap_sos_jax_paper/`:
`docs/PAPER_RESULTS_2026-11-25.md` (section "E4/E5 on contact"), `contact_modes.py`, `paper_runs/contact_root.py`,
`tap_sos_jax/spot_models.py`.

## 0. Summary

**Problem.** Under the honest judge (friction gate in the true law + consistent true step) the hard-task results
collapsed: cube lift 8/40 with 0/8 robust at dt/2, Allegro bar 3/20, block 0/20. The tricks that produced the earlier
numbers have no common story, and the user asked for a general way to warp the landscape, with polynomial optimization
as inspiration.

**Reading of the evidence** (section 1). All earlier schemes relax the *physics* of one trajectory and then tighten.
Three patterns recur: the relaxed problem reaches the goal and tightening loses it; the guidance is first-order and
nearest-point; the lifted IP never converges, so outcomes are path effects.

**Scheme (R2P).** Relax the *choice* of contact, not the physics:

1. `ABS`: a contact-centric polynomial model of the task. Decisions are, per robot contact point and per object face, a
   one-hot mode, a contact point and a force in the exact friction cone. The robot appears only through its contact
   points and their kinematic limits.
2. `REL`: an order-2 sparse moment relaxation, solved to low accuracy with the group's IPM (no certificate needed).
3. `RND`: mode sequences sampled from the relaxation's moments (the user approved this sampling on 2026-12-01).
4. `MFX`: a mode-fixed smooth NLP per sample, in the abstract model, solved in a batch.
5. `XFER`: inverse kinematics and servo inversion from the abstract plan to MuJoCo controls.
6. `POL`: the existing LFDDP / PLF-V as a polisher under the true law, with the true-law judge selecting among samples.

**What decides whether it is useful** (section 4, E7). Under the honest judge, paired seeds:
cube lift at least 16/40 with at least 8 robust at dt/2 (baseline 8/40 and 0/8); elevated placement at least twice its
honest baseline; no loss on the old tasks; median time per solved seed no worse than the backbone.

**Order of work.** E0 (reproduce the existing contact pipeline on PACE, plus one cheap smoothing probe), then two
tracks in parallel: E1 (hand-off on an old task where the polynomial model already exists: push-T) and E2 (the first
new model: a planar pinch lift). The 3D model and the Allegro model are gated on those.

## 1. Evidence the design rests on

### 1.1 Three patterns in our own results

| pattern | evidence |
|---|---|
| Relaxed problem reaches the goal, tightening loses it | Ghost forces: stage A reached the goal 24/24 on fingers-hard, stage B exited clean 2/24. Sweep friction: lifts 34/40, the same plans replayed honestly 0/15, planned honestly 8/40. Free virtual forces: juggling. Light planning cube: hover and yank. |
| Guidance is first-order and nearest-point | Each pad is attracted to its own nearest point (jaw collapse). An opposed pair cancels at first order (contact-location E0, M2). The needed T face 3-9 cm away is invisible (B-stationarity probe). The stack push removes 93% of the cost greedily. Per-face far-field candidates were negative. |
| The lifted IP is a proposal generator, not a solver | mu never changes in 78 traced solves. Adding the FRIC variable at rho ~ 0 changed outcomes (FB 1 solved / 7 near against 0 / 0-1). Seeds flip with GPU rounding. |

### 1.2 What the moment relaxation does differently

- **Contact-centric variables.** In `spot_models.py` the decisions are the face mode (one-hot `lam`), the contact point
  `p` on the object and the force `F`. Every face has variables from iteration 0, so there is no nearest-point myopia.
  Friction exists only at zero gap, so hover-and-yank is not representable.
- **Mixtures of valid modes.** A relaxed solution is a pseudo-distribution over exact-physics trajectories. Tightening
  means committing to a mode sequence; the mode-fixed problem is smooth.
- **Second-order coupling over the whole horizon.** Products such as mode x force and rotation x force are variables.

### 1.3 Numbers from the group's own contact experiments (`PAPER_RESULTS_2026-11-25.md`)

| item | value |
|---|---|
| IPM root, Push T N=30, merged cover, H100 | 6.1 s solve (compile not included; check the column meanings in that table) |
| IPM root, Push Box N=30 | 2.3 s |
| Mode rounding, Push T N=30, 5 random starts + default | 1.5-6.9% above the bound in 9-53 s (300 s budget, 8 CPU workers) |
| Random multistart IPOPT, Push T | 35-58% above the bound |
| Closed-loop cost, Push T default start | local MPC 20.56, relaxation-driven 5.61 |
| Known weakness | under 0.5% state noise warm IPOPT on the complementarity model fails on 6-18 of 20 steps; the notes ask for a mode-fixed or more robust upper-bound engine |

### 1.4 Honest-law baselines to beat (`../handoff_2026-11-30_liftstack/NOTES.md` section 4)

Honest judge = `TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap` (gate in the true law only, consistent true step).

| task | honest baseline | note |
|---|---|---|
| GripperCubeLift s40-79, FPJMR quick | LFJ 8/40; 0/8 robust at dt/2 | paired base law 34/40 was sweep friction |
| Allegro bar `AllegroBBarLift20H` s0-19 | BBJ 3/20 | base law 13/20 |
| Block BF1A / BF2A | 0/20 each (full gate) | launches removed |
| Elevated placement WK38F | **not measured under the honest judge** (4/20 cube-only robust before the law fix) | rerun before comparing |
| GripperCubeLiftAligned | **not measured under the honest judge** | needed for E3 |
| Old-example gate | 110/114 under the honest judge; 114/114 base law (GN2) | old 2D tasks are compared under the base law unless the user decides otherwise |

### 1.5 Earlier negatives this plan must not repeat

Do not re-propose: smoothing tied to the barrier; priced complementarity in the cost; free or adhesive virtual forces
on objects; per-face far-field force candidates inside the lifted IP; extra lifted variables in the exploration IP
(FRIC); shape rounding; a rigid-law plan handed to the polish with no law matching (knob 3/10 against 7/10, see F3).

## 2. The scheme

### 2.1 Pipeline

```
task (MuJoCo model, x0, goal, Q, Qf, R)
  -> ABS   contact-centric POP (StromOCP)                       [tap_sos_jax_paper venv, CPU]
  -> REL   order-2 moment relaxation, IPM root, low accuracy    [GPU]
  -> RND   K mode sequences sampled from the moments            [CPU]
  -> MFX   K mode-fixed NLPs in the abstract model (IPOPT)      [CPU workers, later GPU batch]
  -> XFER  abstract plan -> MuJoCo controls  us[H, nu] (.npz)   [CPU]
  -> POL   LFDDP / PLF-V from --from-us, true-law judge picks   [mujodico venv, GPU]
```

The two repos stay separate processes that exchange `.npz` files. No package edits on either side.

### 2.2 `ABS`: abstraction rules

These rules are meant to be mechanical, so a generator can apply them to any task later (E8). The first models are
written by hand in the style of `spot_models.py`.

1. **Object state.** Pose only at the quasi-static level (`DYN=qs`). Rotation enters as (cos, sin) for planar or
   yaw-only models. Full SO(3) is deferred (decision D-rot).
2. **Robot contact points.** One point per robot collision sphere that can touch the object (gripper: one per pad;
   Allegro: one per fingertip). The benchmark tasks were built with sphere-box contacts, so a pad sphere of radius r
   against a box becomes a point against the box inflated by r.
3. **Modes per (contact point, object box).** One-hot over contact with face j, and free in cell j, where cell j is the
   half-space outside face j. A mode holds over a whole step k -> k+1.
   - Contact with face j: the point is on face j at both ends of the step, inside the face's bounds, the force is in
     face j's friction cone, and the point does not slide on the face during the step (stick).
   - Free in cell j: the point is in the half-space at both ends of the step, and the force is zero.
   - Faces that cannot be reached (the bottom face of an object on the table) get no mode.
4. **Object-environment contacts.** Sphere against plane or box top: plain complementarity (normal force x gap = 0), no
   binaries, as in `push_bot`. Table friction per decision D-sl.
5. **Robot kinematics.** Constraints among the contact points that the mechanism imposes (gripper: both pads at the same
   height, opening inside the stroke; Allegro: each fingertip inside a reach set in the palm frame, fitted offline by
   sampling forward kinematics). Per-step displacement bounds from the measured servo speed (D-speed).
6. **Force limits** from the actuator `forcerange` (gripper grip 40 N).
7. **Friction margin.** The cone uses mu / (1 + m) with m > 0 (D-margin). This is a model parameter for robustness,
   not a cost term.
8. **Cost.** The task's own Q, Qf and R, transcribed: object pose error per stage and at the end, and R on the
   displacement of the wrist and jaws from their start (the servo reference). No term names a contact.
9. **Balance.** `DYN=qs`: forces and torques on the object sum to zero at every stage. `DYN=qd` adds m dx / dt^2
   (velocity forgotten each step). `DYN=full` uses second differences with two consecutive configurations in the
   state, as `push_bot` does. Start with `qs`.

### 2.3 Model ladder

| model | content | per-stage size (estimate) | purpose |
|---|---|---|---|
| A-T, A-B | existing `push_t`, `push_box`, re-parameterized to our PushT2d / PushBox2d geometry, damping and cost | 24 / 18 variables (existing) | hand-off machinery on an old task (E1) |
| M1a `pinch_lift` | pinch plane (jaw axis y, up z), cube translates only, 2 pads x 6 modes, table support | state 5, inputs ~19 | first grasp discovery (E2) |
| M1b | M1a + cube tilt (cos, sin), two bottom corners against the table | state 7, inputs ~24 | tilt, pivot, torque balance |
| M2 `pinch_place` | M1b + pedestal B (fixed, then movable) + table sliding of A | +6 to +10 | carry against push (E4) |
| M3 `grip3d` | 3D, cube yaw-only + height, wrist position + yaw, 2 pads x 9 modes, flat support with a limit-surface sliding law | ~46 inputs + 12 state | GripperCubeLift, stack (E5) |
| M4 `allegro_bar` | 4 fingertips with reach sets, bar yaw-only + height | not estimated | Allegro bar (E6) |

### 2.4 M1a written out

Coordinates: y along the jaw axis, z up. Cube half-size h = 0.025 inflated by the pad radius 0.006 for pad contacts.
Step k -> k+1.

- State x_k: cube centre (y, z); wrist height zw; pad positions yL, yR (independent jaws).
  Pad world points: wL = (yL, zw - d), wR = (yR, zw - d), with d the pad depth below the wrist.
- Inputs u_k: forces fL, fR on the cube (world frame, 2 each); modes lamL, lamR (6 each: contact left / right / top,
  free left / right / top); table normal N >= 0 and tangential T.
- One-hot: lam_j (1 - lam_j) = 0, sum_j lam_j^2 = 1, and the implied products lam_i lam_j = 0.
- Contact mode j, for pad i, with n_j the face normal and r = w_i - (y, z):
  lam_j (n_j . r - h) = 0 at k and at k+1; face bounds lam_j (b - |t_j . r|) >= 0; stick lam_j t_j . (r_{k+1} - r_k) = 0;
  cone lam_j (mu' fn +- ft) >= 0 with fn the force component into the cube.
- Free mode j: lam_j (n_j . r - h) >= 0 at k and at k+1; (sum of free lam) x f_i = 0.
- Table: N (z - h_c) = 0, z >= h_c, |T| <= mu_t N, and no sliding while supported: N (y_{k+1} - y_k) = 0 (decision D-sl).
- Balance: fL + fR + (T, N) - (0, m g) = 0.
- Robot: yL - yR >= 2 r_pad, each jaw inside its stroke about the wrist, zw above the wrist floor, per-step
  displacement bounds, |fn| <= 40 N.
- Cost: 100 |cube - goal|^2 per stage, x40 at the end, plus R-weighted wrist and jaw displacement from the start.

Horizon: N = 10 to 25 abstract steps for the task's 2.5 s. Quasi-static plans can be re-timed, so N is a free choice
(D-N). Every constraint above has degree at most 2 in the variables of one stage clique.

### 2.5 `REL`, `RND`, `MFX`

- `REL`: `build_chain` + `sieve_reduce` + `facial_after` + `ipm_nt.solve_hsd` with the options in
  `paper_runs/contact_root.py`, merged cover first. Stop early: we need moments, not a bound. Record the lower bound
  anyway, since it gives a cost gap for every final plan.
- `RND`: start from `contact_modes.py:base_candidates` (argmax, sticky, minimum-run, plus tempered samples). Two
  extensions, in this order, only if E2 shows the need: joint sampling of both pads' modes from the second moments of a
  stage; then a Markov sampler, which needs the modes in the state.
- `MFX`: `contact_modes.py:solve_modes` pattern (casadi IPOPT on the mode-fixed model), then its switching-time local
  search. `contact_modes.py` is keyed to three model names (`LAM`, `NMODE`); write a generalized copy in our `scripts/`.
- Every `MFX` solution is checked against the original, mode-free model (`incumbent.generic_report`, violation <= 1e-7).

### 2.6 `XFER` and `POL`

- `XFER`: interpolate the abstract pad and wrist path onto the task's time grid; wrist targets = wrist pose; jaw target
  = contact opening minus fn / kp (jaw kp 400); write `us[H, nu]` to an `.npz` with key `us`. The scripted witnesses in
  `../handoff_2026-11-23_bench/scripts/witnesses.py` already build such controls and refine them by re-simulation;
  reuse that logic. Optional `XFER-ilc`: two or three passes of roll out, measure pad tracking error, shift targets.
- `POL` levels, compared in every hand-off experiment:
  - P0: true-law rollout of the `XFER` controls, no optimization.
  - P1: LFDDP only, from the `XFER` controls.
  - P2: the full recipe with `--from-us` (the first exploration then is a coarse excursion from that plan).
- Selection: among the K samples, the true-law judge's metric. Robustness is always reported with the dt/2 judge.

### 2.7 Optional modifiers (each is one flag in the model builder)

| flag | what | why | probe |
|---|---|---|---|
| `KAP` | complementarity products equal kappa instead of 0 | the contact SDPs are degenerate (FAST3 hits caps, IPM has non-finite tails); a positive kappa restores a constraint qualification. Effect on tightness unknown | E0-k on `push_bot` |
| `CMP` | compliant normal law, gap = -fn / k, as in `push_bot` | moves the abstract law towards MuJoCo's soft contact; targets hand-off | E3 if P0 shows a squeeze-depth mismatch |
| `DYN` | qs / qd / full | hammer, flip; falling objects | E5 or later |
| `VISC` | viscous table sliding (displacement proportional to force), as the SPOT pusher models | pushing without stick/slide modes | E4 |

### 2.8 Open design decisions and what settles each

| id | decision | default | settled by |
|---|---|---|---|
| D-sl | table sliding: none / viscous / stick-slide complementarity | none in M1, viscous in M2 | E4: pushing must be representable before "carry beats push" means anything |
| D-rot | rotation: yaw-only / rotation matrix + increments / quaternion (cubic terms) | yaw-only | E5: clique sizes, solve time, and whether solves need the pivot seen in earlier lifts |
| D-N | abstract horizon and step | N = 15 | E2: gap and time against N in {10, 15, 25} |
| D-speed | per-step displacement bound | measure the servo's achievable speed under the true law | E1 / E3 P0 tracking error |
| D-margin | friction margin m | 0.3 | E3: robust-at-dt/2 fraction against m in {0, 0.3, 0.6} |
| D-samp | sampler: independent / joint over pads / Markov | independent + sticky | E2: fraction of samples whose MFX is feasible |
| D-K | samples per seed | 16 | E2 / E3: solve rate against K in {1, 4, 16} |
| D-cover | clique cover | merged | E0, E2: bound and time, merged against default |
| D-solver | IPM / MOSEK / FAST3 at low accuracy | IPM | E2, E5: time to moments that round as well as the converged ones |

## 3. Hypotheses

| id | hypothesis | pass | fail means |
|---|---|---|---|
| HP0 | The existing contact pipeline runs on PACE as documented | Push T N=30 root within 2x of 6.1 s on an H100; rounding within the documented gap range | environment problem; fix before anything else |
| HP1 | On M1a/M1b the relaxation + sampled rounding finds a squeeze-and-lift plan | >= 18/20 seeds with a feasible lift plan (both pads in contact on opposite side faces while the cube rises, goal reached) | relaxation uninformative for grasp modes -> F1 |
| HP2 | Sampling is cheap enough | a feasible plan within K <= 16 samples and <= 60 s per seed after compile | sampler or relaxation too loose -> D-samp, F1 |
| HP3 | On the old push-T task, R2P matches the backbone | PushT2dHard: solved >= backbone - 1 on 30 paired seeds, and lower median time or lower median true cost | hand-off machinery is the problem -> F3, before any new model is blamed |
| HP4 | The abstract lift plan transfers to MuJoCo under the honest judge | GripperCubeLiftAligned: P1 or P2 solves >= 2x the honest backbone baseline and >= 12/20; at least half of the solves robust at dt/2 | F3 by signature (section 5) |
| HP5 | With pushing representable, the relaxation prefers carrying | M2: best plan is a held carry on >= 16/20 seeds | the abstraction's cost or sliding law favours pushing -> inspect D-sl, the goal definition |
| HP6 | The 3D model is tractable | M3 root in <= 120 s on an H100 and < 40 GB | F2 |
| HP7 | R2P beats the backbone on the hard tasks | GripperCubeLift s40-79 honest: >= 16/40 and >= 8 robust (baseline 8/40, 0/8); placement >= 2x its honest baseline | scheme not useful as a front end -> F4, F5 |
| HP8 | Old tasks do not regress | gate unchanged (the front end is opt-in), and HP3 | fix flag scoping |
| HK1 | A positive kappa improves conditioning without ruining rounding | `push_bot` N=30: fewer IPM iterations or no non-finite tail at some kappa, with rounded cost within 2% of kappa = 0 | drop `KAP` |

## 4. Experiments

General: all MuJoCo-side runs follow `HANDOFF_SPEED.md` (GPU, all seeds of an arm in one process, `fast.sh`), paired
seeds, same node for paired arms. Treat 2-3 of 40 as noise. Log every run in `NOTES.md` here.

### E0. Reproduce and probe (tap side only, no new model) — first

- E0-a. On an H100, with `/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv`, run
  `paper_runs/contact_root.py --model push_t --N 30 --cover merged` and `--model push_box`, then `contact_modes.py` on
  the result. Record solve, compile and rounding times separately. Tests HP0.
- E0-b. Accuracy needed for rounding: stop the IPM at 10, 20, 40 iterations and at convergence; round each; compare
  rounded costs. This sets the "low accuracy" budget (D-solver).
- E0-k. `KAP` probe: copy `push_bot` into our scripts with `l (l/k + gap) = kappa`; sweep kappa in {0, 1e-4, 1e-3,
  1e-2} (scaled units) at N = 10 and 30; record iterations, status, bound, rounded cost. Tests HK1.

Outcome rule: HP0 fails -> fix the environment. E0-b tells how early `REL` can stop. HK1 decides whether `KAP` is on by
default in new models.

### E1. Hand-off on an old task: push-T (track 1, can start right after E0-a)

1. Read `../handoff_2026-11-22/scripts/extra_tasks.py` (`PushT2d`, `PushT2dHard`, `_T_XML`): geometry, joint damping,
   time step, pusher size. Re-parameterize `push_t` to it (A-T): T dimensions, pusher radius as inflation, the
   viscous law's coefficients from the joint damping, the task's Q / Qf / R, the pusher start as an extra constraint.
2. `REL` + `RND` + `MFX`, K = 16, seeds 0-29 of PushT2dHard.
3. `XFER`: pusher targets from the abstract pusher path. P0, P1, P2.
4. Baseline, paired: the V14 backbone on the same seeds (stored: T-hard 29/30).

Report per arm: solved, true cost, time split by stage, and the P0 tracking error. Tests HP3 and gives D-speed.
Second old task if time allows: PushBox2d with A-B.

Outcome rule: P0 already solves most seeds -> the hand-off is easy on this family; move on. P0 fails but P1 solves ->
tracking or law mismatch that polish repairs; record which. P1 and P2 both lose to the backbone -> go to section 5
before building on the hand-off.

### E2. First new model: planar pinch lift (track 2, parallel to E1)

1. Write M1a (`scripts/pop_models.py`), with a random-start function matching the lateral offsets of GripperCubeLift
   (cube 7-17 cm from the wrist axis; estimate, check against `bench_tasks.py`).
2. Feasibility check first: a hand-written lift (descend, close, lift) must satisfy the model to 1e-7.
3. `REL` at N = 15, merged and default covers. Record bound, time, clique sizes, memory.
4. `RND` + `MFX` with K = 16 on 20 seeds. Classify each plan: LIFT-HELD (both pads in contact on opposite side faces
   on every step in which the cube rises), ONE-SIDED, NONE.
5. Repeat with M1b (tilt).
6. Sweeps: N in {10, 15, 25} (D-N); K in {1, 4, 16} (D-K); sampler variants only if step 4 fails (D-samp).

Tests HP1, HP2. Also record the mode marginals over time for three seeds: if they are near-uniform the relaxation is
not informative and the plans come from the sampler alone, which is a different (weaker) claim.

### E3. Hand-off of the pinch lift (after E1 step 3 works and E2 passes)

1. Baseline first: the honest backbone on GripperCubeLiftAligned, 20 seeds (not yet measured).
2. `XFER` from M1b plans to GripperCubeLiftAligned (cube yaw 0, so the pinch plane is the jaw plane; the wrist's x and
   y travel is planned by aligning the plane through the cube and the wrist start, then the 3D path is the planar path
   in that plane; state this reduction in the results).
3. P0, P1, P2, K = 4 best `MFX` plans per seed, honest judge, then `finejudge_law.py` at dt/2.
4. Sweep D-margin in {0, 0.3, 0.6} on P1.
5. If P0 fails by squeeze depth or slip, turn on `CMP` and repeat step 3.

Tests HP4. This is the main go / no-go for the 3D build.

### E4. Carry against push (after E2; independent of E3)

M2 with the pedestal fixed, then movable, with viscous table sliding so a push is a legal plan. 20 seeds.
Classify CARRY (A airborne and held for at least 3 abstract steps), PUSH, NONE. Compare the cost of the best carry
plan with the best push-only plan (modes restricted to one-sided contact). Tests HP5.
Then the honest baseline for WK38F must be rerun, and `XFER` + `POL` as in E3 on an aligned placement task.

### E5. 3D gripper model (gated on HP4)

1. Write M3. Measure clique sizes, root time and memory at N = 10 and 15 (HP6). If it does not fit, F2.
2. GripperCubeLift s40-79, honest judge, P1 and P2, K = 4, against LFJ (8/40). Robustness at dt/2. Tests HP7.
3. Stack / placement with the 3D model.
4. D-rot: if solves need tilt (earlier lifts pivoted the cube about the pinch axis), add full rotation for the object.

### E6. Allegro bar (gated on HP7 for the gripper)

M4 with fingertip reach sets from sampled forward kinematics. `AllegroBBarLift20H`, honest judge, against BBJ (3/20).
The thumb-reach problem found on 2026-11-27 (wrist stalls 36-60 mm short) is exactly a reach-set constraint; check
that M4's plans place the wrist within thumb reach.

### E7. Scorecard and verdict

One table, honest judge, paired seeds, backbone against R2P (best `POL` level), with ablations:
no relaxation (samples from a uniform mode prior), no sampling (argmax only), P0 / P1 / P2.

| task | solved | robust at dt/2 | median time, solved | median true cost |
|---|---|---|---|---|
| GripperCubeLift s40-79 | | | | |
| placement (WK38F or its honest successor) s0-19 | | | | |
| Allegro bar s0-19 | | | | |
| PushT2dHard s0-29 | | | | |
| PushBox2d s0-5 | | | | |
| gate (114) | | | | |

Verdict:
- **Useful**: HP7 passes on the cube lift and on one of placement / Allegro bar, HP3 and HP8 pass, and the relaxation
  ablation is clearly worse than the full pipeline (otherwise the value is in the mode-fixed polish, not the relaxation).
- **Useful as a restricted tool**: grasp family only, or only as an escape step from a stalled incumbent (F4).
- **Not useful**: cube lift below 12/40 after the fallbacks of section 6.

### E8. Generator (only after a "useful" verdict)

`ABS` from the MuJoCo model: enumerate collision pairs from the model's contype / conaffinity bits, apply the rules of
section 2.2, reach sets by sampled forward kinematics, cost from Q / Qf / R. Test: the generated models reproduce the
hand-written M1b and M3 results, then run on two tasks that had no hand-written model. Until this passes, the claim
"task-agnostic" is not earned; say so in any write-up.

### Side experiments (run when a GPU is idle; none blocks the main line)

- S1. Batched polish: K LFDDP polishes of one model as one vmapped call against K sequential calls, on the cube model.
  Earlier facts: batched starts gave no gain on a saturated GPU, and pmap over CPU devices crashes the compiler on the
  SAP loops. Measure before designing around a GPU batch.
- S2. Mode-fixed polish in MuJoCo: the dt-0.025 recipe's held-contact option (F2T) from the `XFER` plan, against P1.
- S3. Burer-Monteiro local solve of the same relaxation (`bm.py`) as a cheaper `REL`. Its known failure is the
  certificate (`BM_NOTES.md`), which R2P does not need; its cold-start primal quality on contact is unknown.

## 5. What to change, by signature

| signature | likely cause | action |
|---|---|---|
| Mode marginals near uniform; samples rarely feasible | relaxation loose | implied equalities and RLT (`contact_tightening.py`), merged cover, joint sampler; then F1 |
| IPM non-finite or stalls on the new model | degeneracy, scaling | variable scaling as in the SPOT scripts, `KAP`, sieve / facial options; MOSEK reference via `clique_sos.py` |
| `MFX` feasible, P0 pad path lags the plan | servo lag, speed bound too loose | tighten D-speed; `XFER-ilc` |
| P0: pads arrive, cube slips or is flung | squeeze depth / soft-contact mismatch, margin too small | `CMP`; raise D-margin; jaw target offset from the measured contact stiffness |
| P0 fine at dt, fails at dt/2 | timing knife-edge introduced by the true law, not the plan | hold steps at mode switches in the abstract plan (stay still one step after closing); margin |
| P1 moves away from the plan and ends in the old basin | polish too free | P1 at the fine smoothing level only; S2 held contacts; see F3-iv (needs the user) |
| P2 better than P1 | the plan was near but not in the basin; excursions help | keep P2; record the excursion that fixed it |
| Carry found in M2 but push found in MuJoCo after `POL` | polish reverts to the greedy basin | select by the judge among samples before polishing; P0-first selection |
| M3 does not fit or takes minutes | clique size | F2 |
| Relaxation ablation as good as the full pipeline | the value is in sampling + mode-fixed solves | simplify: drop `REL`, keep the sampler with a cheap prior; report honestly |

## 6. Fallbacks

- **F1. The relaxation is not informative on grasp models (HP1 fails).**
  1. Tighten: implied products, RLT cuts, contact / orientation clique (`CONTACT_TIGHTENING.md` shows a 35% gap
     reduction on Push T with MOSEK).
  2. Small mode branch-and-bound from the root, with a node budget (the group has a route + mode B&B from Nov 17).
  3. `KAP` if E0-k was positive.
  4. Mixed-integer convex model over modes with the object path fixed from the first moments (Gurobi here is limited to
     2 threads / 60 s; keep the model small).
- **F2. The 3D relaxation is too large (HP6 fails).** Shorter N with a coarser abstract step; cliques split per pad;
  FAST3 at low accuracy (memory is its advantage: peak host memory at most 5.4 GiB and about 3.4 GiB of GPU on the N = 60 / 100 contact runs); S3; or a two-level use: the
  planar model in the pinch plane chosen by a small outer enumeration of face pairs (4 for a cube).
- **F3. The hand-off fails (HP3 or HP4 fails).** By signature (section 5):
  i. tracking -> `XFER-ilc`, speed bound;
  ii. law mismatch -> `CMP`, margin;
  iii. geometry mismatch (point against sphere pads, two spheres per pad) -> model both pad spheres;
  iv. the polish destroys the plan -> a proximal term to the hand-off controls inside the polish. This changes the
  polish objective, so **it needs the user's approval** (section 9).
- **F4. Grasp works, transport or placement does not.** Use `REL` + `RND` as an escape oracle: when PLF-V stalls,
  rebuild the abstract problem from the incumbent's true state and remaining horizon and hand back a plan. This
  replaces the LPEC round, which only sees biactive contacts.
- **F5. The scheme fails its verdict.** What survives: the abstract lower bound as a dead-end test for backbone
  incumbents (a large gap flags a bad basin); the mode-fixed solves as a witness generator for new tasks. Then return
  to in-MuJoCo options not yet tried: friction tied consistently to the smoothed normal load with a continuation to the
  honest law, and the dt-0.025 recipe rerun under the honest judge.

## 7. Implementation notes

### 7.1 Code facts (read 2026-12-01; verify before relying on them)

| fact | where |
|---|---|
| A model is a `StromOCP` with `dynamics(x,u,xn)`, `state_eq`, `state_ineq`, `input_ineq`, `stage_eq`, `stage_ineq`, `cost(x,u,xn,k)`, `alias`, `stage_eq_k` | `tap_sos_jax/strom.py:82` |
| One clique per stage (x_k, u_k, x_{k+1}); `push_t` is 24 variables | `tap_sos_jax/spot_models.py` docstring |
| The docstring says the stage-chain solver does not support several cliques per step; the merged cover (`global_cover`) is what the paper runs use for push-box / push-T. Check what `build_chain(o, cliques=cv)` accepts before designing M3's cliques | `bench_contact_fast3.py:33`, `paper_runs/contact_root.py` |
| The SPOT pusher models have **frictionless** pusher contact (tangential force zero in each mode) and viscous object motion | `spot_models.py:_pusher`, `push_box.modes` |
| `push_bot` is fully dynamic (second differences, state alias) with a compliant wall law `l (l/k + gap) = 0` | `spot_models.py:push_bot` |
| IPM entry: `build_chain` -> `sieve_reduce` -> `facial_after` -> `solve_hsd(...)`; moments via `stage_moments`, `moment_dict`; first-moment rounding `incumbent.round_moments` | `paper_runs/contact_root.py` |
| Mode rounding: candidates (argmax, sticky, min-run, samples), IPOPT on the mode-fixed model, switching-time local search, mode-free polish; keyed to three model names | `contact_modes.py` |
| Environment: `tap_sos_jax_paper/.venv` has casadi 3.8.2 and jax 0.12.0.1; `JAX_ENABLE_X64=1` | checked |
| `--from-us <npz pattern with {seed}>`, key `us`; "the first exploration then is a coarse excursion from that plan" | `../handoff_2026-11-25_mech/scripts/lfddp_v_dump_rp.py:306` |
| Gripper: pads are spheres r = 6 mm, two per pad at z = -0.045, -0.025 below the wrist, friction 1.2; jaw position servo kp 400, kv 40, force +-40 N; independent jaws | `../handoff_2026-11-23_bench/scripts/embodiments.py:148` |
| GripperCubeLift: 5 cm, 100 g cubes, friction 0.8; wrist starts at (0, 0, 0.15); cube A at (0.10 +- 0.03, 0.08 +- 0.03), yaw +- 0.5; goal +8 cm; H 50, dt 0.05; cost pos 100, quat 1, Qf = 40 Q; success < 0.01 | `../handoff_2026-11-23_bench/scripts/bench_tasks.py:175` |
| `GripperCubeLiftAligned` = cube yaw 0 | same file, line 484 |
| PushT2d / PushT2dHard: horizon 100 / 140, pusher starts at (-0.1, -0.2), Q on T position 5 and yaw 0.5, Qf = 80 Q | `../handoff_2026-11-22/scripts/extra_tasks.py:43` |
| Honest-judge hooks `TGATE`, `TGATE_SCOPE=true`, `TRUE_STEP=sap`; robustness `finejudge_law.py` | `../handoff_2026-11-25_mech/scripts/plfv_dump.py`, `../handoff_2026-11-30_liftstack/scripts/` |
| Cube-lift recipe wrapper and the debug lane | `../handoff_2026-11-30_speed/scripts/fpjmr.sh`, `fast.sh` |

### 7.2 Scripts to write (all in `handoff_2026-12-01_pop/scripts/`)

| script | content |
|---|---|
| `pop_models.py` | A-T, A-B re-parameterizations; M1a, M1b, M2, later M3, M4; flags `KAP`, `CMP`, `DYN`, `VISC`; each model exposes its mode slices and a hand-written feasible witness |
| `pop_root.py` | `contact_root.py` generalized to our models (model object instead of a name); early-stop option |
| `pop_round.py` | `contact_modes.py` generalized: mode slices from the model, sampler variants, parallel `MFX`, plan classifier |
| `xfer.py` | abstract plan -> `us` npz for a named MuJoCo task; optional ILC passes; P0 rollout under the honest judge |
| `r2p.sh` | one seed range end to end: root, round, xfer, then the existing wrapper with `--from-us` |
| `score.py` | the E7 table from result rows |

Do not edit either package or the `tap_sos_jax*` trees (other sessions use them; an edit also invalidates export
caches on the mujodico side). Import from `tap_sos_jax_paper` and copy what must change.

## 8. Protocol rules

1. Honest judge for every gripper and Allegro number; state the judge next to every rate. Cube-only success for
   placement. Report coarse and dt/2-robust rates separately.
2. Paired seeds, same node, at least 20 seeds or the paired 40; 2-3 of 40 is noise.
3. A baseline quoted from storage must have been run under the same judge. Rerun it if not (section 1.4 lists two).
4. Report time split by stage, with compile time separate.
5. Every abstract model must admit a hand-written witness before any relaxation result is interpreted.
6. Classify plans (LIFT-HELD / ONE-SIDED / CARRY / PUSH / NONE) before counting solves.
7. No cost term that names a contact, no subgoals, no windows. The hand-off passes initial controls only.
8. Negative results go in `NOTES.md` with the signature from section 5.

## 9. Decisions that are the user's

1. **Judge.** This plan assumes the judge-only gate + consistent true step for hard tasks, and the base law for the old
   2D tasks. The judge choice from the liftstack session is still open.
2. **Hand-off as initialization.** R2P hands PLF-V a full initial control trajectory. It is generated by the same rules
   for every task and adds no cost term, but it is a discovery phase outside the solver. Confirm this is acceptable.
3. **Aligned and planar stand-ins.** E3 uses GripperCubeLiftAligned and a planar reduction before the 3D model exists.
4. **F3-iv.** A proximal term to the hand-off controls inside the polish, if the polish keeps destroying good plans.
5. **Hand-written models before the generator.** The generality claim waits for E8.
6. **GPU budget** for E5 and E6, and whether `REL` may use MOSEK on CPU as a reference.

## 10. Effort (estimates, unmeasured)

| step | effort | compute |
|---|---|---|
| E0 | half a day | one H100, under an hour |
| E1 | 1-2 days (model mapping, `xfer.py`) | one H100 |
| E2 | 1-2 days (M1a, M1b, generalized rounding) | one H100 + 8 CPU cores |
| E3, E4 | 1-2 days each | one H100 |
| E5 | 3-5 days | H100 / H200 |
| E6 | 3-5 days | H200 |

Stop rules: HP0 failing stops everything until fixed. HP1 failing after F1 stops the new-model line. HP4 failing after
F3 i-iii stops before E5 and goes to the user.

## 11. First three actions

1. E0-a: run `contact_root.py` and `contact_modes.py` for `push_t` N = 30 on an H100 and post the times in `NOTES.md`.
2. Start `pop_models.py` with M1a and its hand-written witness; confirm the witness satisfies the model to 1e-7.
3. Read `_T_XML` in `extra_tasks.py` and write down the parameter map from PushT2d to `push_t` (geometry, damping,
   cost) before writing any hand-off code.
