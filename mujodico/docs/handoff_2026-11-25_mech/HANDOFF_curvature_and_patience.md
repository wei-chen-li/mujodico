# Cube lift without closure: exploration patience and contact-normal homotopy (plan, 2026-11-25 night)

Status: **plan.** Sections 4-9 have not been run. The evidence in section 1 was measured tonight; its results log is
section 13 of `../handoff_2026-11-24_pace/HANDOFF_model_homotopy.md` ("2026-11-25 night: capsule vs cube mechanism").

All paths are relative to this folder (`mujodico/docs/handoff_2026-11-25_mech/`) unless they start with `../` or with
`mjx/`, `trajopt/`, `examples/` (package paths under `mujodico/`).

Task conventions as before: `GripperCubeLift` / `GripperCapsuleLift`, real start, H = 50 steps of 0.05 s, all-zero controls,
success = true-law metric < 0.01. Seeds 0-19 for pilots, 20-39 for confirmation.

## 0. Summary

Tonight's finding, in one paragraph. Grasp discovery happens in the lifted-IP exploration: both jaws first converge on
the object's near side, then (on a round object) the pads slide around it to opposite sides, and the LFDDP stage that
follows pinches and lifts within a few iterations. A flat face offers no such slide because the contact normal does not
change along it. Separately, the solver ends its first exploration after 20 iterations without a true-law improvement,
which is shorter than the slide takes.

This plan turns that into three workstreams plus one diagnostic stream:

| | Workstream | Kind | What changes | Vanishes / reverts |
|---|---|---|---|---|
| A | Exploration patience | solver | the first exploration is not ended before the true law responds; what it hands to LFDDP | flags off = today's solver |
| B | Contact-normal homotopy | planning model | box contacts keep true gaps and points; side-contact normals are turned toward the radial direction | weight 0 = true law; judge never sees it |
| C | Slide speed and conversion | diagnostics | nothing adopted; finds why the cube's slide takes 140-195 iterations and why half of the straddles are not converted | - |
| D | Closure with A | cost + solver | closure term unchanged, run under the A rules | closure off = A alone |

A is the main bet for round objects and a precondition for testing anything else. B is the main bet for the cube. C
feeds B. D is the "combined with closure" option.

## 1. Evidence this plan rests on

All from instrumented runs (`scripts/lfddp_v_dump.py`) on CPU. "Round 0" = first exploration plus at most 60-100 LFDDP
iterations, no cycles, no LPEC (`--vcycle 0 --cycle 0 --lpec 0 --budget 60`). It measures discovery, not the final
solve rate. Classes are those of `scripts/census.py`: STRAD = both jaws within 6 mm of the object with opposed contact
normals.

| Label | Arm | Exploration reached STRAD | Handed off STRAD | Lifted (r < 0.3) | Solved |
|---|---|---|---|---|---|
| H0 | capsule, today's rules | 8/20 | 4/20 | 4/20 | 3 |
| H1 | capsule, `--ip-stall 80` | 17/20 | 13/20 | 12/20 | 9 |
| C2 | cube, `--ip-stall 80 --handoff-from iterate` | 0/20 | 0 | 0 | 0 |
| Z0, Z1 | cube centred in front of the gripper (`GripperCubeLiftY0`) | 0/5 | 0 | 0/8 | 0 |
| RJ | cube, jaw-command weight 100 (`GripperCubeLiftRJ100`) | 0/7 | 0 | 0/7 | 0 |
| A1 | cube, inner-cylinder shape in planning, rounded judge, exploration 160 | 10/12 | 5/12 | 6/15 | 6 (rounded task only) |
| N1 | cube, cylinder normals only (`ROUND_MODE=ncyl`), true judge, exploration 160 | 6/20 | 3/20 | 1/20 | 0 |
| N1h | unmodified solver `--from-us` the N1 plans | - | - | 2/5 | 2/5 |
| N2 | cube, radial normals only (`ROUND_MODE=normal`), true judge, exploration 240 | 12/32 | 10/32 | 9/40 | 4/40 |
| N2b | N2 with today's 20-iteration stall | 0/19 | 0 | 1/20 | 0/20 |
| N2f | N2 with fidelity cycles (`--lpec 0`) | - | - | 6/15 | 4/15 |
| N2k | N2 + `SMOOTH_KAPPA=0.01` | - | - | 4/20 | 3/20 |
| N3 | N2 with exploration 400 | - | - | 5/20 | 0/20 |

Other measured facts used below:

- Capsule slide (seed 3): summed pad normal force 0.02 -> 0.37 N while the net horizontal pad force stays <= 0.09 N
  (push fraction 0.90 -> 0.17). Cube, true normals: push fraction stays 0.9, summed force <= 0.1 N (`scripts/an_push.py`).
- Baseline capsule solves by lateral offset of the object along the jaw axis (stored CB0 + CB0c rows): 9/13 at
  y <= 6.8 cm, 2/15 mid, 0/12 at y >= 9.1 cm. With `--ip-stall 80`, seeds at 9.4 and 10.9 cm solve.
- N2 straddles form at IP iterations 140-195 (capsule: 25-60). Many N2 runs end with the pads on adjacent faces
  (class SAME with opposition about 0).
- About 15% of N2 explorations end before their cap because the IP stops on its own (hand-off "cap" at 55-236
  iterations: `HS.paused(Sip)` false, i.e. `Sip.status != CONTINUE`).
- Shape rounding does not transfer: 3 of 3 checked A1 plans shift the true cube 50-80 mm; also the outer cylinder
  (`ROUND_MODE=ocyl`), because the soft planning cylinder is penetrated at the true corners.
- `--ip-stall 80` in the full solver lengthens every excursion and eats the iteration budget: closure +
  `--ip-stall 80` gave 0/4, all at 0.638. It is a probe flag, not a fix.
- Closure in round 0 only: 0/7 with today's rules, 0/6 with `--ip-stall 80 --handoff-from iterate` (LFDDP from the
  gapped iterate stops within 5-40 iterations). Closure's stored solves all come from LPEC rounds.
- Smoothed pad force at sig 1 (`scripts/law_probe.py`): 0.23 N at zero gap, 0.12 N at 1 mm, 0.03 N at 5 mm, per
  pad sphere; identical for cube and capsule.

Reference solve rates (full solver, seeds 0-19): cube no term 0/19, cube smoothness only 1/20, closure 7/20, closure +
smoothness 15/20, closure discovery then closure-free polish 18/20; capsule no term 6/20, capsule smoothness 14/20.

## 2. Constraints and design rules

User constraints (unchanged): no random sampling, no informed initial guesses, no windows or subgoals, no explicit
search over contact sequences. A cost term is acceptable if it is well motivated; a model-level change is preferred.

Rules taken from tonight:

| Rule | Evidence |
|---|---|
| Judge a discovery idea by the class of the exploration's hand-off before counting solves. | Solved-seed samples misled the first reading tonight; the census corrected it. |
| Never test a discovery idea under the 20-iteration stall. | N2b 0/20 vs N2 4/40; the earlier FA-3 0/20 was the same arm. |
| A planning-geometry change must keep true gaps and contact points. | A1 and A2 plans knock the true cube. |
| Compare objects on the same seeds. | Capsule solves depend strongly on the seed's lateral offset. |
| A solver flag that changes exploration length must not change later excursions or the budget. | K03s 0/4. |
| Nothing is adopted without seeds 20-39 and the old-example gate. | Unchanged from the earlier handoffs. |

## 3. Goals, metrics, statistics

Reported for every arm:

- Census of the first exploration (`scripts/show_census.sh <dir> <prefix> <Task>`): reached STRAD, handed off STRAD.
- Lifted (r < 0.3) and solved (r < 0.01), with the same-seed counts of the references in section 1.
- Iterations to the first straddle; total iterations; LPEC rounds; wall time.
- For full-solver arms: miss classes (`../handoff_2026-11-24_pace/scripts/diag_misses.py`), validity
  (`plan_check.py`), steadiness (`juggle_stats.py`).

Targets:

| Target | Number |
|---|---|
| T1 Capsule, no cost term, full solver with A | >= 14/20 (today 6/20; smoothness arm 14/20) |
| T2 Cube, no closure, full solver with A + B | >= 10/20, confirmed on seeds 20-39; stretch 14/20 |
| T3 Cube, closure + A | >= 15/20 with median iterations of solved runs <= 400 (closure + smoothness today: 765) |
| T4 Old examples with every adopted change | gate >= 88/90, knob 20/20, AllegroPen 2/2, AllegroCube 2/2; median time within +10% |

Statistics: paired seeds. Against the cube's 0/19, 5/20 is the smallest clear effect (Fisher p about 0.05). Against
15/20 a difference below 4 solves is not readable at n = 20. Round-0 arms are screens only; a claim needs the full solver.

## 4. Workstream A: exploration patience

### 4.1 What is wrong today (code facts)

In `../handoff_2026-11-23_bench/scripts/lfddp_v_bench.py`:

- `explore(...)` ends on `stalled = it_ip - (lp_ if use_prog else last_acc) >= stall_ and not (stall_guard and last_acc == 0)`.
  The first exploration is called without `stall_guard` (line 748), so it ends 20 iterations after the last time the
  true metric improved, or at iteration 20 if it never did. Any improvement counts, including 1e-5 from a graze.
- Cycle excursions and `--from-us` starts pass `stall_guard = v_guard >= 2`, which is why later excursions run to
  their cap and why the smoothness arm's capsule solves appear there.
- `start_point(Sip, sig, handoff_from)` hands over the true-law incumbent (`--handoff-from incumbent`, V15). Before
  real contact that is the do-nothing plan or an early graze, not the iterate the exploration ended on.
- The loop condition `ip_its + it < total_budget + v_budget * n_v` counts exploration iterations against the budget.
- `--warm-ip` is the first exploration's cap and also the default cycle cap (`v_cap if v_cap > 0 else warm_ip`).

### 4.2 Changes (bench copy; back up to `results/lfddp_v_bench_pre_patience.py.bak` first; mirror in `scripts/lfddp_v_dump.py`)

| Id | Flag | Behaviour | Default |
|---|---|---|---|
| A-1 | `--ip-guard 1` | first exploration: before the true law has responded, only the cap ends it. "Responded" = `r_inc < (1 - tau) * r_start` (tau 0.05), not any improvement. After a response the usual stall applies, counted from the last tau-relative improvement. | 0 |
| A-2 | `--ip-cap-first N` | cap of the first exploration only; `--warm-ip` keeps its meaning for cycles | = `--warm-ip` |
| A-3 | `--handoff-from auto` | incumbent if the true law has responded, else the exploration's iterate | incumbent |
| A-3b | `--handoff-from itersim` | the iterate's controls re-simulated under the smoothed law at the hand-off level (a consistent trajectory) | - |
| A-4 | (no flag) | iterations of the first exploration beyond 80 are not counted in `total_budget` | on with A-2 |
| A-5 | `--ip-restart 1` | if the IP stops on its own before the cap and the true law has not responded, restart it from its current iterate (fresh filter and barrier) up to the remaining cap; log `int(Sip.status)` in `streams` in every case | 0 |

A-3b exists because the gapped iterate was a poor LFDDP start in the closure arm (stopped in 5-40 iterations), while
the simulated incumbent of a straddle converts quickly.

### 4.3 Unit and regression checks (CPU, under an hour)

| Id | Check | Pass |
|---|---|---|
| U-A1 | all new flags off: capsule seed 3 and cube seed 0 | rows identical to tonight's (capsule seed 3 true_goal 0.0009935718348955869, 32 + 50 iterations) |
| U-A2 | `--ip-guard 1 --ip-cap-first 80` on capsule seeds 0, 10, 12 | first exploration runs past iteration 20; seeds 0 and 12 hand off STRAD (as H1) |
| U-A3 | `--handoff-from auto` on capsule seed 10 (straddle at iteration 25, incumbent one-sided under today's rule) | hand-off class STRAD |
| U-A4 | budget: with `--ip-cap-first 240` a run that explores 240 iterations still gets its full LFDDP and cycle budget | `it` reaches `--budget` when unsolved; cycles start |
| U-A5 | later excursions unchanged: `streams[1:]` caps and stall counts of a cube run | identical to the same run without the flags, from the first cycle on, given the same incumbent |
| U-A6 | `--ip-restart 1` on N2 seeds 0 and 5 (IP stopped at 69 and 133) | status logged; exploration continues to the cap |

### 4.4 Experiments

Job lines as tonight (`scripts/remote.sh <jobid> <jobfile>`, one line per process, `SEEDS=a,b,c` for seed lists).

**E-A1 Capsule, round 0 (screen, 20 seeds each, about 40 minutes on 12 cores).**

| Label | Flags | Reference |
|---|---|---|
| PA | `--ip-guard 1` | H0 4/20 lifted, H1 12/20 |
| PB | `--ip-guard 1 --handoff-from auto` | H1 |
| PC | `--ip-guard 1 --handoff-from itersim` | H1 |
| PD | PB + `--ip-cap-first 160` | H1 |

Gate: best arm >= 12/20 lifted (H1). Pick the arm with the most STRAD hand-offs; ties go to the simpler flag set.

**E-A2 Capsule, full solver, no cost term** (label PAf, seeds 0-19 then 20-39). Target T1. Also record how many
solves need no LPEC round and the median iterations (today: 11 of 11 without LPEC, about 80 iterations).

**E-A3 Capsule, full solver, smoothness** (PAk). Question: does the smoothness term still add anything once the
first exploration is patient? Reference 14/20.

**E-A4 Cube, full solver, A only** (PAc). Expected 0-1/20 (C2 says the exploration has no path). Run once for the
record; it is the baseline for B.

**E-A5 Other gripper tasks, A only** (`FULLLAW=1`, GripperCubeStack, PegInsert, Drawer, LegTwist, seeds 0-4, one
solve per allocation). The peg and leg are round bars; A alone may already change them. Census first, solves second.

**E-A6 Gate** (section 8).

## 5. Workstream B: contact-normal homotopy

### 5.1 Definition

For a pad sphere against a box, in the planning model only:

```
dist, pos   as the true sphere-box collider (unchanged)
n_true      true outward surface normal at the closest point
n_round     normal of the rounded shape:  core mode   unit(p_local - clip(p_local, -core, core)), core = h - min(h)
                                          vaxis mode  horizontal radial direction from the box's vertical axis
w           blend weight (see 5.3)
n           unit((1 - w) n_true + w n_round)
```

Core mode is `ROUND_MODE=normal` (a cube's core is its centre, a bar's core is its axis segment); vaxis mode is the
new `ROUND_MODE=ncyl`, which leaves top and bottom contacts untouched. Both exist in
`../handoff_2026-11-24_pace/scripts/round_patch.py` and are keyed on the planning-model marker
(`contact_far_field_margin >= 0`); judge models (`ROUND_GJ=0`) use the package collider.

Why it should work: sliding a pad along a flat face now turns its force direction, so the summed pad force can grow
while the net push stays bounded, as on the capsule. Why it is safe where shape rounding was not: the pads cannot be
planned inside the true box, and every plan is judged by the true law throughout.

Known model error: in contact, the planning normal differs from the true face normal by the angle between the jaw
axis and the face normal (up to about 29 degrees on these seeds). With pad friction 1.2 the true contact force can
point along the planning normal (friction cone half-angle 50 degrees), so the lift is realizable; the yaw torque the
real squeeze applies is not represented.

### 5.2 Checks before spending solves

| Id | Check | Pass |
|---|---|---|
| U-B1 | `scripts/test_ncyl.py` (exists) and the same test for core mode: gap and contact point identical to the package collider, frames orthonormal, finite derivatives | errors <= 1e-9, 0 non-finite |
| U-B2 | lifted dynamics with `cf = Phi` equals the planning `true_step` along the witness (force law and force application use the same normal) | equal to 1e-9 |
| U-B3 | judge untouched: witness true-law rollouts with the patch on and `ROUND_GJ=0`, seeds 0-2 | bit-identical |
| P-B1 | witness in the planning model: roll the certified witness under the normal-blurred smoothed law at sig 1, 0.1, 0.01, 1e-3, both modes, seeds with yaw 5, 18 and 29 degrees (3, 0, 8) | metric < 0.01 at sig <= 1; record the cube's yaw drift per seed |
| P-B2 | push-fraction derivative: at a pad hovering 3 mm in front of a face, d(push fraction)/d(slide along the face), both modes and the true normals | nonzero for both modes, zero for true normals |

If P-B1 fails at fine levels for the large-yaw seeds, the planning model must return to true normals at fine levels:
go straight to the phase or level coupling of 5.3 and do not run always-on arms on those seeds as evidence.

### 5.3 Where the weight comes from (three implementations, in order of cost)

| Id | Scheme | Implementation | Cost |
|---|---|---|---|
| B-i | Two phases, offline | phase 1 = tonight's N2 / N1 (weight 1 everywhere in planning, true judge); phase 2 = unmodified solver `--from-us` the phase-1 plan. Plans exist in `results/en/plans/`; `scripts/prep_phase2.py <RESDIR> <label> <Task> <out> <thr>` writes the start plans and prints what the true law does with them. | none; two compiles per seed |
| B-ii | Phase split in one process | the lifted-IP planner (`lms`, `HS`) is built with weight 1, the LFDDP object `S` from a second `IppasLiftedMultipleShooting` with weight 0. The collider must tell the two planning models apart at trace time: add a static field `contact_normal_blur` beside `contact_far_field_margin` in `mjx/_src/types.py`, set by a new `normal_blur` argument of `lifted_shooting_transcription` (`trajopt/_src/transcriptions.py`). Package edit; invalidates the export cache once. Quick version without a package edit: encode the second model in the marker (far-field margin 0.01 vs 0.01 + 1e-9) inside `round_patch.blur_of`. | half a day |
| B-iii | Level-coupled weight | `w = W * clip(log10(sig / sig_min) / log10(sig0 / sig_min), 0, 1)`. Needs the level in the force-application step: `dynamics(x, w)` takes no smoothing today, and the IP passes the runtime smoothing only to the stage equality (`equality_param='contact_smoothing'`, `examples/methods/ippas_lifted_multiple_shooting.py:441`). Add a `dynamics_param` to `trajopt/_src/fatrop_ref/ippas.py` and an `eps` argument to `step2` / `_step_given_efc_force`; pass `eps` from `LFDDP` (`f(x, w)` calls in `lin`, `forward`, `rollout`, `track_roll`). | about a day; U-B2 at every level |

Run B-i first: it costs nothing and decides whether B-ii is worth building.

### 5.4 Experiments

All arms use the A rules chosen in E-A1 (written `A*` below), true judge, `IPPAS_EXPORT=''`.

**E-B1 Phase 2 from tonight's plans (B-i).** `prep_phase2.py` on N2, N2k, N3 with threshold 9 (always the incumbent)
and with threshold 0 (always the working plan); then the unmodified solver with `--lpec 2 --from-us`. Labels N2h
(incumbent), N2hw (working plan). 20 seeds. Read-outs: solved, and solved split by the phase-1 census class.
Pass: >= 60% of the phase-1 STRAD hand-offs solve. Reference: N1h 2/5 from N1 plans of which 3 were straddles.

**E-B2 Always-on weight, full solver** (extends N2f): core mode and vaxis mode, `A*`, exploration cap 240, cycles and
LPEC on, seeds 0-19. Labels NF (core), NFv (vaxis). Reference: N2f 4/15 with `--lpec 0` and without A-4.

**E-B3 Phase split (B-ii)**, if E-B1 passes: labels NS (core), NSv (vaxis). This is the candidate for T2.

**E-B4 Weight dose.** W in {0.5, 1, 1.5, 2} for the better mode. Tonight W 0.5 gave 0/15 lifted. W > 1 extrapolates
past the radial direction (`n = unit(n_true + W (n_round - n_true))`); it tests whether the slide speed follows the
turning rate.

**E-B5 With smoothness.** Best arm + `SMOOTH_KAPPA=0.01` (tonight N2k 3/20 vs N2 3/20 on seeds 0-19: no difference
in round 0; the full-solver result is unknown).

**E-B6 Confirmation.** Best arm on seeds 20-39, with the A-only cube arm on the same seeds.

**E-B7 Other objects.** Core mode on the bar tasks (peg, leg: the core is the bar's axis, the normals are a
capsule's), stack (scope `robot`: cube A's corner spheres against cube B stay sharp), drawer. `FULLLAW=1`, seeds 0-4,
one solve per allocation. Census first.

**E-B8 Gate** (section 8).

## 6. Workstream C: why the cube's slide is slow and half of the straddles are lost

No solves are needed for C-1 to C-3; they read tonight's dumps (`results/en/N2_*.pkl`, `N1_*.pkl`, `N3_*.pkl`,
`results/eh/H1_*.pkl`).

**C-1 Slide profile.** New script `scripts/an_slide.py`: per exploration iterate, the opposition of the two jaws'
normals (planning normals and true normals), jaw openings, pad lateral position along the near face, summed and net
pad force. Compare capsule H1 and cube N2 on the same seeds. Output: iterations spent (a) converging on the near
side, (b) moving apart along the face, (c) turning the corners, (d) closing on the side faces.

| Hypothesis | Measure | Supported if |
|---|---|---|
| S1 Over-closing: the jaws close fully onto the middle of the near face before they start to open (seen on N1 seed 3: openings 6 / 2 mm) | jaw openings at the end of (a); share of iterations in (a) + (b) | (a) + (b) take more than half of the iterations to the straddle |
| S2 Corner stall: runs that end as SAME with opposition near 0 stop at the corner because the true gap's closest feature changes there | pad positions of the SAME runs | pads within 8 mm of a vertical edge in most of them |
| S3 Small steps: the IP takes short steps throughout | accepted step sizes and regularization in the IP trace (needs `record_trace`; rerun 3 seeds) | median primal step below 0.1 during (b) |
| S4 Self-termination | `Sip.status` of the runs that end before the cap | a single status code dominates |

**C-2 Kinematic screen.** `scripts/slide_toy.py`: top view, gripper pose (x, y, yaw fixed) and two jaw openings, two
pad discs, object = disc or square. Potential per stage: `- mu sum log F(gap_i) + c |sum F(gap_i) n_i|^2` with the
measured tail law `F(gap) = 0.16 / (gap + 0.7 mm)` N and the cap `0.09` N on the net push used to set `c`. Gradient
flow from tonight's observed arrival poses. It must first reproduce three facts: disc ends antipodal; square with
true normals ends on the near face; square with radial normals ends antipodal but later. Only then use it to rank the
variants of E-B4, FB-B1 and FB-B2 before solver runs. If it cannot reproduce the three facts, drop it and say so.

**C-3 Conversion losses.** For every STRAD hand-off that did not lift (N2: 10 handed off, 4 solved): roll the
hand-off plan under the true law and the planning law, and record the cube's yaw and shift during the pinch, jaw
commands, and which LFDDP event ended the run (`events`). Classes: (L1) the planning model lifts and the true law
does not follow (model error; expect large-yaw seeds); (L2) neither lifts within the budget (too few iterations: the
grasp is at the end of the horizon and must move earlier); (L3) LFDDP reports "converged" at once (as capsule H1
seed 10 and the closure arm).

**C-4 First-exploration Hessian.** V15 runs cycle excursions with `--ip-hess-cycle 0` (Gauss-Newton on the dynamics)
and the first exploration with `--ip-hess 1`. Round 0, capsule and cube N2, `--ip-hess 0`: labels HG, NG. Read-out:
iterations to the first straddle. Cheap (two arms of 20 seeds).

**C-5 Barrier level.** `--ip-mu` / `--ip-mumin` in {1e-3 / 1e-2 (today), 1e-2 / 1e-1, 1e-3 / 1e-3} on cube N2,
seeds 3, 7, 8, 10, 15, 19. Read-out as C-4.

## 7. Workstream D: closure with the A rules

Closure's stored solves all come from LPEC rounds, i.e. from later, stall-guarded excursions. Question: does a
patient first exploration find them in round 0?

| Label | Settings | Reference |
|---|---|---|
| KA | `CLOSURE_W=0.3 CLOSURE_ELL=0.05`, `A*` | closure 7/20 (9/20 on seeds 20-39) |
| KJA | KA + `SMOOTH_KAPPA=0.01` | closure + smoothness 15/20, median 765 iterations |
| KJAq | KJA, then closure off and kappa 0.03 `--from-us` (the earlier polish pipeline) | 18/20, 17/20 |
| KN | closure + core-mode normals (E-B2 settings) | KA |

Read-outs: solved, iterations to the solve, share solved without an LPEC round, juggling statistics. Target T3.
Closure stays a discovery-phase term in any pipeline that is proposed for adoption (it fails AllegroPen when always
on).

## 8. Old examples (gate) and generality

Required before any default changes: `../handoff_2026-11-24_pace/scripts/gateK.sh <label> ENV=VAL ...` (vgate set +
knob + AllegroPen x2 + AllegroCube 0:2, Gurobi license sourced). It passes environment variables; check how
`../handoff_2026-11-22/scripts/vgate.sh` forwards extra solver flags before the first run, and add an `EXTRA` variable
if it does not.

| Change | Tasks it touches | Watch for |
|---|---|---|
| A-1 guard | every task whose true law does not respond in the first 20 exploration iterations | longer first explorations; time. On the gate tasks the object is usually reached early, so the guard should rarely bind: report how often it does. |
| A-3 hand-off | runs whose exploration ends without a true-law response | LFDDP starting from a gapped iterate |
| A-5 restart | runs whose IP stops on its own | repeated restarts at a stationary point: cap at 2 |
| B normals, scope `robot` | PushBox2d, PushT2d, AllegroCube, tool tasks with box parts | pushes that rely on the face normal (pushing a box straight along a face): with radial normals an off-centre push is planned as partly sideways |

Pass: T4. Report the gate separately for A alone, B alone and A + B.

Generality checks beyond the gate: PushT2dHard seeds 0-29 with B (reference 29/30; its misses were wrong-face basins),
and the planar two-finger tasks, where radial normals could help or hurt.

## 9. When things go wrong: fallback methods and tests

### 9.1 Workstream A

**FA-1 The guard costs solves or time on the gate.** Make it conditional on the exploration still approaching:
keep exploring only while the smallest gap among robot-to-scored-object contact pairs (from the contact list, as the
closure and reach terms identify them) has fallen by at least 10% over the last 20 iterations, or the opposition of
the two closest robot contacts is still rising. Test: U-A2 again, then the gate. This uses contact-list structure but
prescribes nothing.

**FA-2 The iterate hand-off stalls LFDDP** (class L3). In order: `itersim` (A-3b); 10 further IP iterations with the
barrier cut by `--mu-fac` before the hand-off; hand off at sig 0.1 instead of 1. Test on the 6 closure seeds and
capsule seed 10.

**FA-3 The exploration stops on its own and the restart does not help.** Read the status code (S4). If it is a
line-search or restoration failure, restart from the last iterate with the regularization raised; if it is
"acceptable" convergence at a one-sided pose, that is a true stationary point of the lifted problem and belongs to
workstream B, not A.

**FA-4 A gives the capsule less than H1 in the full solver.** Fall back to the probe flag in round 0 only
(`--ip-stall 80` for the first exploration, restored afterwards) and check U-A5.

### 9.2 Workstream B

**FB-B1 The slide stays slow or stops at the corners** (S1, S2 supported; E-B2 below 7/20). Variants, ranked by the
toy of C-2 if it validates, otherwise in this order:

1. Over-rotation (E-B4, W 1.5 and 2).
2. Blurred gap in the far field only: `gap_plan = gap_true + s(gap_true) (gap_round - gap_true)` with the outer
   cylinder as the round shape, `s = 0` below 1 mm and 1 above 5 mm (smoothstep). Contact stays exact; the attraction
   no longer points at the middle of the face. New mode `ROUND_MODE=nfar`. Unit tests as U-B1 plus: `gap_plan <=
   gap_true` everywhere and equal below 1 mm.
3. Squeeze at a distance with radial normals. `../handoff_2026-11-24_pace/scripts/ffsq_patch.py` adds a pairwise push
   between robot contacts weighted by the opposition of their normals; it scored 0/57 because true box normals are
   never partly opposed. With radial normals the opposition rises continuously during the slide. Arm: core-mode normals
   + `FFSQ_K0=1`, round 0, 20 seeds, census.
4. Jaw-command weight during exploration only (R on the jaw commands 100 in the first exploration, restored after),
   to stop the over-closing of S1. Tonight it failed alone (0/7) because the wrist did not centre; with radial normals
   the near pad has a reason to move outward. Arm on `GripperCubeLiftRJ100` + core mode first (round 0), then as a
   phase-only weight if it helps.

**FB-B2 Straddles form but are lost** (C-3 class L1, E-B1 below 60%). Phase split B-ii; if still lost, phase 2 with a
fine-level start (`--lpec-start fine --sig0 0.1`), and the earlier polish settings (kappa 0.03).

**FB-B3 The witness does not survive in the planning model** (P-B1 fails). Use vaxis mode (no vertical component), or
the near-field fade: weight `w = W * smoothstep(gap / 2 mm)`, so that contacts closer than about 2 mm use the true
normal. Check P-B2 again: the hover distance during the slide is 1-4 mm, so the fade may remove the effect; if it
does, B-ii is the only option.

**FB-B4 Core mode fails on bars or tools** (E-B7). Per-object cores: the medial segment of the box's longest axis in
the body frame, not `h - min(h)` in the geom frame; for composite objects, the union of the parts' cores.

**FB-B5 The gate fails for B on push tasks.** Restrict B to free-joint objects (the closure term's scope), or to the
exploration phase (B-ii already does this).

### 9.3 If no closure-free arm reaches 7/20 on the cube

Deliver, in this order of preference:

1. **Closure confined to the first exploration**, under the A rules: closure weight on in the first exploration, zero
   afterwards. The bench driver already passes a runtime multiplier `aux_w` to the auxiliary cost terms (`Pof(boosts, sig)`;
   today it only scales them up at coarse levels through `HOMO_P`); let it carry a 0/1 phase switch.
   This is the earlier discovery-then-polish pipeline with one compile, and it keeps closure out of every later phase.
2. **Shape rounding with a safe transfer**: phase 1 on the inner cylinder (A1: 10/12 straddles), then keep only the
   final gripper pose of the plan and re-plan the approach to it from above with the unmodified solver. This uses the
   rounded model as a pose generator. It is close to a subgoal; ask before running.
3. **A contact-mode step at stalls.** Excluded so far; stop and discuss.

### 9.4 Statistics traps

- A round-0 arm at 3-4/20 is not different from 0-1/20 at n = 20 on solves; use the census counts (reached STRAD),
  which separate arms much more clearly (0/20 vs 12/32 tonight).
- Do not pool seeds 0-19 and 20-39 when the arm was chosen on 0-19.

## 10. Order, compute, schedule

| Stage | Work | Compute | Wall |
|---|---|---|---|
| 0 | Code A-1..A-5 with U-A1..A6; U-B2, U-B3, P-B1, P-B2; `an_slide.py`; C-1, C-3 on tonight's dumps | interactive node | half a day |
| 1 | E-A1 (80 round-0 runs), E-B1 (40 full runs from stored plans), C-4, C-5 | 3 CPU allocations of 12 cores | 2-3 h |
| 2 | E-A2, E-A3, E-A4 (full solver, 60-80 runs); E-B2 (40 runs) | 4 allocations | 3-4 h |
| 3 | By gates: B-ii and E-B3; E-B4, E-B5; workstream D (60-80 runs) | 4 allocations | 4 h |
| 4 | Confirmation on seeds 20-39 for the best A, B and D arms; E-A5, E-B7 (one solve per allocation) | 4 allocations + single-solve allocations | 3-4 h |
| 5 | Gate for every candidate default (A, B, A + B) | 1-2 H200 + CPU | 2 h |
| 6 | Results log (section 13), GIFs of best and worst plans | - | 1 h |

Costs measured tonight: a round-0 run with a 240-iteration exploration takes 5-8 minutes on about 2.4 cores after a
5-minute compile; a full solve 20-40 minutes. One process handles many seeds with one compile.

Operational notes:

- Instrumented runs: `LFV=dump DUMP=<dir>/<label>_{seed}.pkl bash scripts/run_dump.sh <Task> <a:b> <label> <out.jsonl> [flags]`;
  on an allocation: `scripts/remote.sh <jobid> <jobfile>`. Summaries: `python3 scripts/rows.py <RESDIR>/logs`.
- The 16-core / 32 GB interactive node kills solver processes beyond about 4 at once (each grows to 5-7 GB over many
  seeds). Give each 12-core allocation 60-72 GB and at most 6 processes.
- Patches need `IPPAS_EXPORT=''`; runs that reach Gurobi need `source pace_env.sh` (the run scripts do it).
- `--ip-stall` is a probe only (section 1). When raising `--warm-ip`, pass `--v-cap 80` and raise `--total-budget` by
  the same amount until A-2 and A-4 exist.
- Analysis of a rounded-shape arm must run with the same `ROUND_*` environment plus `ROUND_GJ` set, or the census is
  computed in the true geometry (`scripts/mechlib.py`).
- Back up `lfddp_v_bench.py` and `round_patch.py` before each edit, as the earlier `.bak` files.

Stop points (discuss before going on): E-A6 gate fails after FA-1; E-B1 below 60% and FB-B2 does not recover it;
section 9.3.

## 11. Hypotheses

| # | Hypothesis | Tested by | Falsified if |
|---|---|---|---|
| A1 | The 20-iteration stall, not the object, limits the capsule without a cost term | E-A2 | full solver with A below 10/20 |
| A2 | A meaningful-response guard reproduces `--ip-stall 80` without touching later excursions | U-A2, U-A5, E-A1 | PA-PD all below 12/20 lifted, or later streams change |
| A3 | The smoothness term's capsule gain is the later patient excursions | E-A3 vs E-A2 | PAk exceeds PAf by 4 or more solves |
| A4 | The guard is neutral on the old examples | E-A6 | gate below 88/90 or time up by more than 10% |
| B1 | Turning the planning normal along flat faces is what lets the pads separate | P-B2, census of E-B2 vs E-A4 | reached-STRAD count of E-B2 not above the A-only cube arm |
| B2 | A straddle found with blurred normals is a usable start for the true model | E-B1 | below 60% of STRAD hand-offs solve |
| B3 | The remaining loss is model error at fine levels, removed by the phase split | C-3, E-B3 vs E-B2 | NS not above NF |
| B4 | The slide speed follows the normal's turning rate | E-B4, C-1 | iterations to the straddle do not fall from W 1 to W 2 |
| B5 | Core-mode normals carry over to bars and tools without per-task design | E-B7 | no change in census class on peg and leg |
| C1 | Over-closing onto the middle of the face is the main cost of the cube's slide | C-1 | (a) + (b) below half of the iterations |
| D1 | Closure solves in round 0 once the first exploration is patient | workstream D | share solved without LPEC unchanged |
| O1 | No adopted setting hurts the old examples | section 8 | T4 fails |

My confidence: A1 and A2 likely; A3 probable; A4 probable but untested; B1 likely (census already 12/32 vs 0/20);
B2 uncertain (2/5 on a small sample); B3 uncertain; B4 open; B5 open; C1 open; D1 uncertain (closure in round 0 gave
0/13 tonight, under either rule).

## 12. Risks

- **Small numbers.** The cube evidence for B is 4/40 solved and 9/40 lifted in round 0. The census (12/32 vs 0/20) is
  the solid part. Nothing here shows that B reaches T2.
- **The normal blur is a model error in contact**, not only at a distance. P-B1 and C-3 measure it; B-ii removes it
  from the feasible phase.
- **The guard changes how long every hard task explores.** Time on the benchmark tasks that never respond (Allegro
  tool tasks) will rise by up to the cap per excursion; A-2 bounds it.
- **The planning-model marker** (`contact_far_field_margin >= 0`) is a convention. B-ii's quick version leans on it
  harder; prefer the dedicated field before adopting anything.
- **Push tasks** may rely on true face normals; section 8 decides.
- **The toy of C-2 can mislead.** It is used only after it reproduces three known outcomes, and never as evidence.

## 13. Results log

Run 2026-11-25/26 night (Claude Code session).  Directories under `results/`: `pa` (U-A1, E-A1), `checks` (U-B*, P-B*, C-1, C-3),
`eb1` (E-B1), `c4` (C-4, U-A6), `cf` (E-A4, E-B2), `eb3` (E-B3, U-A5), `ea2` (E-A2, E-A3), `gate` (E-A6 logs; rows in
`../handoff_2026-11-22/results/vcycle/gateO.jsonl`, labels GA0 / GA1).  Summaries: `bash scripts/status.sh`.

### 13.0 Summary (2026-11-26 morning)

**Targets.** T1 capsule, no cost term: **met** (A\*: 20/20 on s0-19, 17/20 on s20-39).  T4 gate: **passes** for the full A\*
(GA2: 112/112 + AllegroPen 2/2 + AllegroCube 2/2, median time 0.97x).  T2 cube >= 10/20 without closure: **not met**
(best NSW15 8/20, NS 7/20; confirmation s20-39: NS 5/20, NSW15 6/20).  T3 closure + A\* >= 15/20: **not met** (KA 7/19; KNS =
closure + split normals 7/20 and 7/20 on s20-39).

**Candidate default (user decides):** `--ip-guard 1 --ip-cap-first 160 --handoff-from auto` (A\*).  Gate-clean, no slower, and
the capsule lift needs no cost term with it.

**Hypotheses:** A1 supported (patience, not the object, limited the capsule).  A2 supported (guard = `--ip-stall 80` census,
later excursions unchanged).  A3 supported (smoothness adds nothing under A\*: 17/20 vs 20/20).  A4 supported (gate).
B1 supported (blurred normals: cube straddles 0 -> ~35-45% of seeds; push fraction derivative nonzero).  B2 supported
(E-B1: 7/7 straddle hand-offs solve).  B3 partly (split converts better than always-on: NS 7 vs NF 4, KNS 7 vs KN 1/10).
B4 falsified (W 2: 0/5; W 1.5 ~ W 1).  C1 falsified (S1 over-closing: (a)+(b) = 23%; slow part = corners).  D1 not supported
(closure + A\* 7/19 = closure before).  B5, E-A5, E-B7, C-2, C-5, S3, B-iii not run.

**What limits the cube:** discovery.  A straddle hand-off appears in ~1/3 of the seeds even with blurred normals; once
handed off, it converts (7/7).  Arms differ on WHICH seeds they solve (union over arms 16/20 on s0-19), so per-seed
outcomes are close to chance at this rate.

**Beyond lifting (user request 2026-11-26):** stacking and carrying fail for capsule AND cube (CS 0/20, KS 0/4, CC 0/7,
KC 0/6) by a different mechanism: the goal can be partly reached by PUSHING object A along the table, the first exploration's
true-law response is that push, and the incumbent never turns into a grasp.  Allegro bar lift (new task, certified):
A\* 0/10, baseline 1/10, FFM 0.05 / 0.1 0/9: the three fingers settle on one side of the bar and the thumb (which must
reshape by ~1 rad on 3 joints) never closes; the capsule's slide mechanism has no Allegro counterpart here.

### 13.1 Code

- Workstream A in `../handoff_2026-11-23_bench/scripts/lfddp_v_bench.py` (backup `results/lfddp_v_bench_pre_patience.py.bak`),
  mirrored in `scripts/lfddp_v_dump.py` (= bench + `results/dump_instrumentation.patch`): `--ip-guard 1` (A-1),
  `--ip-cap-first N` (A-2, with A-4: first-exploration iterations beyond `--warm-ip` are free of `--total-budget`),
  `--handoff-from auto | itersim | autosim` (A-3 / A-3b; first hand-off from scratch only, later hand-offs use the incumbent),
  `--ip-restart 1` (A-5, at most 2 restarts).  Every exploration's `streams` entry now logs `status`, `paused`, `responded`,
  `restarts`.  All flags off = the previous code (U-A1).  The guard also suppresses the mistrust test before a response.
- Dump: `DUMP_KINDS=ip,ddp0,ro` restricts the dump to what the census needs (the full dump rewrites the whole list every
  LFDDP iteration).  `LFV=dumpold` runs the pre-patience dump copy (`results/lfddp_v_dump_pre_patience.py.bak`).
- B: `ROUND_MODE=ncore` in `../handoff_2026-11-24_pace/scripts/round_patch.py` (core-mode blend with weight W = `ROUND_G`;
  W = 1 equals `normal` at g = 1; out-of-scope pairs exactly true; backup `results/round_patch_pre_ncore.py.bak`).
- B-ii quick version: `ROUND_SPLIT=1`.  The driver builds the LFDDP object (and the LPEC step) on a second planning model with
  far-field margin 0.01 + 1e-9; `round_patch.blur_of` gives that model the true normals; the lifted IP (first exploration and
  every cycle excursion) keeps the blur.  Check `scripts/test_split.py`: the two laws differ by 0.4-2.0 on the same states;
  a `blur_of` trace shows margin 0.01 -> 1.0, 0.010000001 -> 0.0 (package collider).
- Gate wrapper `scripts/gateA.sh <label>` with `EXTRA="<flags>"`: gateK.sh on the bench driver (`LFV=bench`; the original
  `lfddp_v.py` does not have the new flags).  The class flags of `vplf.sh` come first, so PushT2d / PushBox2d keep
  `--handoff-from true`.
- Analysis: `scripts/an_slide.py` (C-1), `scripts/an_conv.py` (C-3), `scripts/test_ncore.py` (U-B1), `scripts/pb_checks.py`
  (U-B2, U-B3, P-B1, P-B2), `scripts/status.sh`.
- Pitfall found: in-process comparisons of two planning models must not share a Python closure over a loop variable (my first
  split test compared one model with itself).  Swapping `CD._COLLISION_FUNC` inside one process does take effect per trace.

### 13.2 Unit and regression checks

| Id | Result |
|---|---|
| U-A1 | pass.  Cube s0: old and new code identical (0.568130310654324, 39 + 80 its).  Capsule s3 on the same node: identical (0.002752568879727287, 32 + 50); tonight's stored 0.00099 differs at IP iteration 5 by 1e-14 (other node type), not from the change. |
| U-A2 | pass.  PA explores to 80 on every seed; s0 and s12 solve. |
| U-A3 | pass on the class (PB s10 hands off STRAD), but LFDDP from the gapped iterate then stalls (stall-boost 20, converged-sharpen 21; r 0.638): FA-2 case.  PC (itersim) s10 also 0.638. |
| U-B1 | pass: `normal` and `ncore` (W 0.5, 1, 2), cube and bar: gap and point errors 0, frames orthonormal (9e-16), 0 non-finite Jacobians, `ncore` W 1 = `normal` g 1 (2e-16), W -> 0 = true normal. |
| U-B2 | pass: f(x, [u, Phi_s]) vs true_step along the witness, both modes, 4 levels: max 1.3e-13. |
| U-B3 | pass: judge rollouts bit-identical with either patch installed, seeds 0-2. |
| P-B1 | pass, but weak: the witness grasps the face centres with the jaw aligned to the face, so vaxis normals are unchanged there and core normals only tilt vertically (+-0.24-0.35, symmetric).  Metric <= 0.0004 at sig 1-1e-3, yaw drift 0.0 deg, seeds 3, 0, 8.  The off-centre model error shows up in C-3 instead. |
| P-B2 | pass: two pads 3 mm in front of the face at x = +-s: d(push fraction)/ds = 0 for true normals; -4.2, -7.6, -9.9, -11.1 /m at s = 0.5, 1, 1.5, 2 cm for both modes. |

### 13.3 Workstream C (diagnostics)

**C-1 slide profile** (`checks/slide_{H1,N2,N1}.txt`).  Capsule H1: 17/20 straddle, median 40 IP its to it = (a) 25 + (c) 20.
Cube N2 (40 seeds): 20 straddle, median 172 = (a) 35 + (b) 5 + (c) 117.  The slow part is (c): one pad has turned the corner
onto the adjacent face, the other has to cross the near face and turn the other corner.  S1 (over-closing) NOT supported:
(a) + (b) = 23% of the iterations to the straddle.  S2 partly supported: of 17 runs ending SAME, 14 have at least one pad within
8 mm of a vertical edge (5 both).  Jaw openings when both jaws arrive (median L/R): capsule 28/9 mm, cube 22/4 mm.

**C-3 conversion losses** (`checks/conv_N2.txt`, the 10 N2 STRAD hand-offs): 4 solved (3, 7, 11, 20).  L1 model error 3
(s8, s26, s33: planning model lifts 56-80 mm, true cube 10-20 mm and yaws 26-43 deg in the pinch = the unrepresented yaw
torque); L2 2 (s15, s19: the planning model does not lift either within the budget); L3 0.  Lifted-not-solved s2 (0.028).
Reading: the main loss after a straddle is model error -> phase split (B-ii) is the right next step; built and running (E-B3).

**C-4 Hessian** (round 0): capsule HG (`--ip-hess 0`, H1 otherwise): 0/20 lifted (H1 12/20), all one-sided.  The dynamics
curvature in the first exploration is necessary for the slide.  Cube NG (N2 settings + `--ip-hess 0`, round 0, 20 seeds):
the opposite picture: the IP iterate reaches a straddle in 15/20 (N2: 9/20 on the same seeds) and much earlier (first straddle
median IP it 20 vs 170), but keeps it in only 4 and hands off 0 (incumbent hand-off), 0 lifted.  Open lead (not run): GN first
exploration under A* with the iterate hand-off; check first whether these early GN 'straddles' are real (pads penetrating?).

**U-A6 / S4 (IP self-termination):** N2 seeds 0 and 5 with `--ip-restart 1`: the IP stopped on its own at its 69 / 133 with
status 5 = LINESEARCH_FAILED, the restart from the iterate failed again with the same status after 34 / 32 its (2 restarts each),
no response, 0.539 / 0.608 (as N2).  S4 supported (line-search failure); a plain restart does not help -> FA-3 (restart with
raised regularization) is the next step, not run.

### 13.4 Workstream A

**E-A1 capsule round 0** (seeds 0-19; census = IP reached STRAD / hand-off STRAD / lifted; solved):

| Arm | Flags | Census | Solved |
|---|---|---|---|
| H1 (reference) | `--ip-stall 80` | 17 / 13 / 12 | 9 |
| PA | `--ip-guard 1` | 17 / 13 / 12 | 11 |
| PB | + `--handoff-from auto` | 17 / 17 / 13 | 12 |
| PC | + `--handoff-from itersim` | 17 / 17 / 15 | 13 |
| PD | PB + `--ip-cap-first 160` | **20 / 20 / 20** | **19** (s5 0.069) |

PA = H1 in the census on every count: the guard reproduces `--ip-stall 80` in the first exploration only (A2 supported).
A* = PD flags for the capsule (`--ip-guard 1 --ip-cap-first 160 --handoff-from auto`); the cube arms use cap 240 (N2: its
straddles form at 140-195).

**E-A2 capsule, full solver, A\*, no cost term (PAf):** seeds 0-19 **20/20** (reference: no term 6/20, smoothness 14/20);
confirmation seeds 20-39 **17/20** (misses s24 0.618, s28 0.625, s33 0.625).  T1 (>= 14/20) met and confirmed: 37/40.
Most solves need no cycle: hand-offs at 80-160 IP its, then LFDDP.  **A1 supported.**

**E-A3 capsule, full solver, A\* + `SMOOTH_KAPPA=0.01` (PAk):** 17/20 (misses s12, s14, s17), i.e. not above PAf (20/20 on the
same seeds).  **A3 supported:** the smoothness term's capsule gain was the later patient excursions; with a patient first
exploration it adds nothing.

**E-A4 cube, A\* only (PAc, cap 240):** 0/12 solved, 0 lifted so far (as expected; 8 seeds re-running after an accidental kill).

**E-A6 gate (T4), A\* vs baseline on matched 4-core H200 jobs** (rows GA0 / GA1 in `gateO.jsonl`): both 112/112 (vgate 90 +
knob 20 + ... as listed) + AllegroPen 2/2 + AllegroCube 2/2.  Median time ratio GA1/GA0 over the 114 runs 0.97 (per task
0.63-1.07; total 4074 s vs 4237 s).  **CORRECTION:** GA1 tested only `--ip-guard 1 --ip-cap-first 160`: every vplf.sh
class sets its own `--handoff-from` (incumbent; PushT2d/PushBox2d true) BEFORE the extra flags and opt() takes the first, so
`auto` was ignored on every gate task (rows' cfg.handoff_from).  The guard bound often (first exploration > 20 its: knob
12/20, FingersHardLong 7/24, PushBox2d 6/6, PushSphere2d 4/10, AllegroBall 3/10, pen 2/2, AllegroCube 2/2).  Rerun with the
full A\* as GA2 (`scripts/gateA.sh` now calls `vplfA.sh` / `vgateA.sh`, where $EXTRA overrides class flags).  Candidate default:
`--ip-guard 1 --ip-cap-first 160 --handoff-from auto` (cap 240 used on the cube arms).

**U-A5** pass: `--from-us` (N2 working plan s8, `--lpec 0`) with the A flags (+ `--ip-restart 1`) and without: identical streams,
events and result (0.0027034700831170483, 62 + 9 its).

### 13.5 Workstream B (cube)

| Arm | Settings (all A\*, cap 240, true judge) | Solved / lifted |
|---|---|---|
| PAc | true normals | 0 / 0 of 12 |
| NF | core normals always on (planning) | 4 / 9 of 20 |
| NFv | vaxis normals always on | 4 / 5 of 20 |
| NS | B-ii split, core normals in the IP only | 6 / 6 of 14 (running) |
| NSv | B-ii split, vaxis | 5 / 5 of 14 (running) |
| N2h | E-B1: unmodified solver `--lpec 2 --from-us` tonight's N2 incumbent | 5 / 5 of 12 (running) |
| N2hw | same from the N2 working plan | 4 / 4 of 13 (running) |

On the 14 seeds NS has finished, NF solved 3: the phase split converts more of the straddles (C-3 said model error was the main
loss).  T2 (>= 10/20) not reached by any arm so far.

### 13.6 Extensions requested 2026-11-26 01:30 (user away 8 h): stacking and an Allegro grasp

New tasks in `scripts/mech_tasks.py` (registered through bench_tasks.register; witnesses certified under the true law):
- `GripperCapsuleStack`: GripperCapsuleLift's model (capsule A on 4 hidden feet; the feet touch the table AND cube B) with
  GripperCubeStack's horizon (90 x 0.05 s) and goal (A centred on B's top, yaw = B's yaw + 90 deg, B undisturbed).  Witness
  (grasp at mid height, lift, carry, turn the wrist, place, release): metric 0.0000 on seeds 0-2; zero controls 5.3-7.5.
- `AllegroBarLift`: AllegroHammer's embodiment and contact conventions (Allegro palm down on a 6-DoF wrist, 14 contacts:
  4 fingertip + 2 palm capsules vs the bar, 4 fingertip ends + 4 bar supports vs the table) with the hammer replaced by a
  plain bar (capsule r 1.5 cm, 14 cm, 100 g, friction 1) lying on the table; hand starts 22 cm up, fingers open.  Goal: bar
  8 cm up, at rest; cost on position + velocity only (`pose_Q(..., w_rot=0)`: the bar rolls ~40 deg about its own axis in
  the pinch, physically meaningless for a round bar).  75 x 0.04 s.  Witness (pinch, lift, wrist target corrected by the
  measured sag / slide): metric 0.0001 on seeds 0-4; zero controls 0.638.

Runs: CS = capsule stack with PAf's settings (A\*, full V15, no cost term), seeds 0-19 (results/st); KS = cube stack with
the best cube-lift arm (B-ii split + A\* cap 240), seeds 0-9 (results/st); AllegroBarLift A\* (ABa) vs V15 baseline (ABb),
seeds 0-9 each, one H200 each (results/al).  Also: NS confirmation seeds 20-39 (results/eb6); GN lead NSG (split + A\* +
`--ip-hess 0`) and NSGs (same with `--handoff-from autosim`), seeds 0-9 (results/gn).  (The stack / eb6 / gn rows are written
to a jsonl named `--ip-guard.jsonl` by a job-file slip; the logs carry every row.)

Interim (02:00):
- NS (B-ii split, core) final on seeds 0-19: **7/20** (s2, 6, 7, 8, 11, 15 + one more); NSv 5/20 (+1 lifted).  Best closure-free
  cube arm; T2 (10/20) not reached.  NS confirmation seeds 20-39 running (2/3 so far).
- GN lead (split + A\* + `--ip-hess 0`): NSG 0/4, NSGs (autosim) 0/3, nothing lifted -> stopped; the early GN 'straddles'
  of C-4 do not convert.  PAc (A\* only, cube) stopped at 0/16 (1 lifted).  KA (closure + A\*) 2/11.
- AllegroBarLift: A\* (ABa) 0/10, V15 baseline (ABb) 1/10.  Each run 2-14 min on an H200 (exhausted after 3 unproductive
  cycles + 1 LPEC round).  Mechanism (dumps): by IP it 25 the three fingers (ff, mf, rf) touch the bar from the SAME side
  (normals +x, -1..-2 mm), the thumb stays 29-77 mm away on the other side, thumb joints do not move (thj0 at its upper
  limit 1.4), the wrist stays 30-57 mm short of the pinch pose: the Allegro analogue of the cube's one-sided trap; the true
  law never responds (hand-off = iterate after 160 its).  Probe running: planning far-field margin FFM 0.05 / 0.1 (ABf5,
  ABf10) so the thumb feels the bar at 5-8 cm.
- Launched: E-B5 NSk (NS + `SMOOTH_KAPPA=0.01`, seeds 0-19), D KN (closure + core normals always on + A\*, seeds 0-9),
  E-B4 NSW15 / NSW2 (split, `ncore` W 1.5 / 2, seeds 0-9).

Interim (02:40):
- **E-A6 gate, full A\* (GA2, `--handoff-from auto` really applied via vplfA.sh): all pass** (112/112 + AllegroPen 2/2 +
  AllegroCube 2/2), median time 0.966x GA0 (total 4174 s vs 4237 s).  The iterate hand-off bound on PushBox2d 3/6 and the
  knob 1/20; elsewhere the true law responded in the first exploration.  **T4 passes for the full A\*.**
- Stacking (CS capsule, KS cube): every finished seed misses (CS 0/3: 1.1-2.4; KS 0/4: 0.55-1.07).  Plans PUSH object A
  across the table toward B (cube A ends 1-6 cm from B at table height; the capsule is pushed or knocked over, s3 tilt 152 deg):
  the 23 cm xy goal can be approached without a grasp, a local minimum the lift goal does not have.  KS stopped; CS continues.
- New carry tasks (`GripperCubeCarry`, `GripperCapsuleCarry`): the lift goal (8 cm up, at rest) moved halfway toward B
  (10-13 cm), 90 steps; pushing alone cannot reach it.  Witness 0.0000 (s0-2), zero controls 1.7-2.3.  Runs: CC (capsule,
  PAf settings, s0-19), KC (cube, NS settings, s0-9) in results/cr.
- Allegro FFM probe first attempt died at import (plfv_dump's FFM path lacked handoff_2026-11-22/scripts; fixed), resubmitted.
- KA (closure + A\*) 5/15; KN (closure + always-on core normals) 1/9; NSk (NS + kappa 0.01) 2/4; NSW15 (split, ncore W 1.5)
  3/6 (s3, 4, 7; NS on the same 6 seeds: 2) -> extended to s10-19; NSW2 0/3.  NS confirmation s20-39: 3/8.

Interim (05:05):
- **Carry fails by the push basin too:** CC (capsule carry, PAf settings) 0/7: every plan DRAGS the capsule along the table to
  the goal xy (moved 104-130 of 105-130 mm, on target) and never lifts it (final z +0.0-1.5 cm; metric 0.56-0.67 = the
  missing 8 cm).  KC (cube carry, NS settings) 0/6 (nothing moved).  Both stopped.  Capsule stack CS 0/16 (pushes).
  Reading: when part of the goal is reachable without a grasp, the first exploration's true-law response IS the push, the
  incumbent becomes a push plan, and no later excursion finds the grasp from there.  A\* fixes 'the true law has not
  responded yet'; it does not help once a push already gives a meaningful response.
- **KNS (closure + B-ii split normals + A\*) 6/10** (s0, 2, 6, 7, 16, 19): on the same 10 seeds NS solved 3, KA 2, union 4;
  KNS also solves s0 and s16 that neither solved.  Confirmation s20-39 launched (results/ed, KNS_c.jsonl); KNS15 (same with
  ncore W 1.5) s0-9 launched.  NS s20-39: 5/16; NSW15: 7/16; NSk: 4/18 (no gain from smoothness).

Interim (05:55), cube lift, solved s0-19 / s20-39:

| Arm | s0-19 | s20-39 |
|---|---|---|
| NS (split, core) | 7/20 | 5/20 |
| NSv (split, vaxis) | 5/20 | - |
| NSW15 (split, ncore W 1.5) | 8/20 | 6/20 |
| NSW2 (W 2) | 0/5 (stopped) | - |
| NSk (NS + kappa 0.01) | 4/20 | - |
| NF / NFv (always-on normals) | 4/20 / 4/20 | - |
| KA (closure + A\*) | 7/19 | - |
| KN (closure + always-on core normals) | 1/10 | - |
| KNS (closure + split) | 7/20 | 7/20 |
| KNS15 (closure + split W 1.5) | 1/10 | - |
| PAc (A\* only) | 0/17 | - |

Different arms solve different seeds (union over arms on s0-19: 16/20).  **E-B1 (B2): pass.**  The unmodified solver from
tonight's N2 plans solves **7/7** of the phase-1 STRAD hand-offs (incumbent start; working-plan start 5/7) and 0/13 of every
other class.  Conversion of a blurred-normal straddle under the true model is not the problem; the cube is limited by
DISCOVERY (straddle hand-off in ~7/20 seeds), and E-B4/E-B5/D variants do not move that rate beyond noise.

All runs finished 07:19; every allocation released.

### 13.8 A\* adopted as default (user decision 2026-11-26)

- `../handoff_2026-11-23_bench/scripts/lfddp_v_bench.py` and `scripts/lfddp_v_dump.py`: defaults now `--ip-guard 1
  --ip-cap-first 160 --handoff-from auto` (backups `results/lfddp_v_{bench,dump}_pre_defaultA.py.bak`).  V15 behaviour:
  `--ip-guard 0 --ip-cap-first -1 --handoff-from iterate` (or the class value below).
- Wrappers `../handoff_2026-11-22/scripts/vplf.sh`, `scripts/vplfA.sh`, `scripts/run_dump.sh`,
  `../handoff_2026-11-23_bench/scripts/run_plfv.sh`, `run_plfv_x.sh`: with `LFV=bench|dump` the class `--handoff-from`
  (incumbent; true for PushT2d / PushBox2d) becomes `auto` = the GA2 configuration; `HFA=` (empty) restores the class value;
  without LFV the original `lfddp_v.py` runs (it has no A\* flags) with the class values as before.  Backups
  `results/*.pre_defaultA.bak`.
- Timing evidence (GA2 vs GA0, 116 runs): total 0.985x, median per-run 0.97x; only PushBox2d slower (sum 1.11x: the
  iterate hand-off binds on 3/6 seeds, first exploration 28 -> 116 its; slowest seed 2 -> 11 s).

### 13.7 Operations log

- 00:19 the interactive allocation (7320781) was OOM-killed (extern step 33 GB: the ssh / VSCode side).  srun job steps on the
  compute slices survived; nothing in flight was lost from that.
- Restarting a stuck arm (C-4 NG / U-A6 N2r: no dump after 2 h, apparently stalled before the first IP chunk) I used
  `pkill -f "plfv_dump.py GripperCubeLift"` inside an srun step: pkill matches every process of the user on the NODE, and
  cs_3 shares its node with cs_12, so it also killed the 5 PAc processes (seeds 10, 11, 14, 17, 18 re-running).
- **02:39 scratch quota full** (/storage/ice1/5/3/gchou3: 295.7 / 300 GB, 902k / 1M files; mostly other projects'
  tap_sos_jax_* directories, incl. rss runs started that night): every solver process died writing its dump
  (`OSError: [Errno 122] Disk quota exceeded`), also the Allegro FFM GPU jobs; noticed 03:47.  All killed arms resumed at
  03:58 WITHOUT dumps (`scripts/resume.py`: missing seeds only, rows to <label>_r.jsonl + logs): CC, KC, KNS, NS (s20-39),
  NSW15, NSk, CS.  Allegro FFM probes not resumed (0/9, thumb never closes).  This results tree is ~4 GB.
- Dispatchers now run as 1-core batch jobs (`scripts/dispatch_job.sh`, so they do not depend on an interactive node); inside a
  batch job srun inherits SLURM_* and started one copy per CPU (36 processes for 3 lines, killed at once): the script unsets
  SLURM_* and `remote.sh` passes `-n1 -N1`.

(continued below as runs finish)

## 14. Diagnostics round 2026-11-26 (user: run the three diagnostics; why does the cube stall at edges; blur / anneal;
## conditioning; easy vs hard seeds; new methods; z-heavy / xy reweighting for stack and carry)

All under `results/dg/` (logs, dumps `<label>_<seed>.pkl`, `slide_*.json|txt`, `trace_*.json|txt`, `land_*.txt`, `blend_*.txt`).

### 14.1 Code
- `scripts/lfddp_v_dump.py` (backups `results/lfddp_v_dump_pre_{trace,hsched,bsched}.py.bak`): `IP_TRACE=1` (ippas trace rows in
  every 'ip' dump: it, mode, obj, inf_pr, inf_du, log10 mu, |d|, delta_w, alpha_du, alpha_pr, type, ls); `STOP_FIRST=1`
  (census only: exit after the first hand-off, one seed per process; prints `STOPFIRST {...}`); `HESS_SCHED=h0:K:h1`
  (first-exploration curvature weight h0 before IP it K, h1 after; relinearize + filter reset); `BLUR_SCHED=W:K`
  (first exploration on a second planning model with ncore weight W -- far-field marker +2e-9 -- until it K, then a fresh IP
  start on the run's model).
- `../handoff_2026-11-24_pace/scripts/round_patch.py`: marker +2e-9 -> `BLUR_SCHED` weight (backup `results/round_patch_pre_bsched.py.bak`).
- `../handoff_2026-11-24_pace/scripts/visc_patch.py`: `VISC_AXES` (damped free-joint dofs, e.g. `xyZ` = horizontal translation
  + yaw), and with `ROUND_SPLIT=1` the LFDDP / LPEC model (+1e-9 marker) is undamped (backup `results/visc_patch_pre_axes.py.bak`).
- `scripts/mech_tasks.py`: `_reweight` variants `<GripperCapsuleCarry|GripperCapsuleStack|GripperCubeCarry>{Z10,Z30,Z100,XYT,Z10XYT}`
  (A's z weight x k in Q and Qf, hence in metric_Q; XYT = no stage xy weight on A, Qf / metric unchanged).
- `scripts/run_dump.sh`: census lines (`STOP_FIRST=1`) whose log exists are skipped; `scripts/remote_q.sh` / `dispatch_q.sh`
  (queue of P lines per allocation).
- Analysis: `an_thumb.py` (Allegro), `an_blend.py` (push basin), `an_trace.py` (IP trace by slide phase), `an_land.py`
  (landscape around a stalled iterate), `an_rw.py` (reweighted plans), `an_slide.py` + arrival geometry (`conv_*`) and `prof`.

### 14.2 Diagnostic 1: push basin (carry / stack)
- True-law cost along the straight control blend push plan -> scripted grasp witness (`blend_CC_{0,1,5}.txt`): trajectory
  cost 168-190 at the push plan, 225-4000 in between (capsule knocked over, dz -72 mm), 85-105 at the witness.  The grasp is
  the better optimum (half the cost); the push plan is a separate basin.  r(0) reproduces the logged metric.
- First exploration: capsule stack (CS dumps, 8 seeds): only seed 2 ever straddles; 5 end ONE / FAR with push fraction 0.95-1.0.
  Capsule carry (CC0 census, 4 seeds so far): 0 straddles, jaws closed to 5-10 mm (capsule lift: 28/9 mm), push fraction 0.9-1.0,
  explorations end at 75-160 its: the push is the true law's first response, after which the stall rule ends the exploration.

### 14.3 Diagnostic 3: Allegro thumb (`an_thumb.py`, ABa / ABf10 dumps)
Joint limit ruled out: the certified witness keeps thj0 at its limit (1.4) too; the planned thumb even leaves it (1.0-1.3).  The
witness's thumb motion is mainly thj3 1.32 -> -0.11 (and thj2 0.05 -> 0.68); plans never move thj3.  Default margin: thumb
27-41 mm from the bar, total planning force ~0.3 N vs 8-140 N per finger, joint torque ~1% of the fingers'.  FFM 0.1: thumb
reaches 6 mm on seed 0 (4.6 N), still 39 mm on seed 2; still unsolved.  The thumb has (almost) no signal at the default margin.

### 14.4 Diagnostic 2 + cube questions: first-exploration census with IP traces (GripperCubeLift s0-19, A*, cap 240)
| Arm | planning normals / IP | straddle ever | straddle at end | its to straddle | IP failed (resto/step) | median delta_w |
|---|---|---|---|---|---|---|
| CT0 | true | 0 | 0 | - | 4 | 180 |
| CW1 | ncore W 1 | 4 | 4 | 130-190 | 0 | 98 |
| CW15 | W 1.5 | 9 | 9 | 50, 160-230 | 4 | 167 |
| CW2 | W 2 | 4 | 3 | 55-140 | 4 | 136 |
| CW3 | W 3 | 6 | 4 | 25-170 | 11 | 177 |
| CI5 | shape rounding g 0.5 | 1 | 0 | 25 | 2 | 122 |
| CW1L / CW15L | W 1 / 1.5, cap 480 | 4 / 9 | same seeds and its as cap 240 | | 0 / 5 | |
| CH05 / CH03 / CH01 / CH0 | W 1.5, curvature 0.5 / 0.3 / 0.1 / 0 | 10 / 7 / 11 / 15 | 8 / 6 / 4 / 7 | GN: 10-90 | 9 / 15 / 18 / 11 | 74 / 9 / 0 / 0 |
| CS0301 / CS0601 / CS05801 | HESS_SCHED 0:30:1 / 0:60:1 / 0.5:80:1 | 9 / 11 / 9 | 6 / 6 / 6 | 10-55 | 15 / 17 / 9 | |
| BS340 / BS380 | BLUR_SCHED W 3 -> 1.5 at it 40 / 80 | 8 / 6 | 4 / 3 | 25-150 | 14 / 11 | 134 / 136 |
| VH1 / VH3 / VA1 | W 1.5 + IP-only viscosity beta 1 xyZ / 3 xyZ / 1 all axes | 7 / 2 / 6 | 6 / 2 / 5 | 55-220 | 6 / 3 / 5 | 145 / 129 / 64 |
| PT (control) | capsule lift, true | 20 | 20 | 15-145 | 0 | 50 |

'Straddle at end' re-checked on the HANDED-OFF iterate (incumbent when the true law responded): CW15 8, CH05 8, all others
<= 7; PT 20.  (VH3 seed 19 was cut by the allocation release; 19 finished.)

**Why the cube stalls (answers).**
1. Signal.  The cost only rewards lifting, which needs opposed squeezing; on a flat face the normal is constant, so moving the
   pads apart along the near face earns nothing until they pass the vertical edges (true normals: 0/20 straddles, 15/20 never
   bring both jaws in).  Normal blur supplies the rotation; W 1.5 is the best weight.  The typical stall: both pads on the two
   vertical edges that bound one face (azimuth separation ~85-90 deg, opposition ~0; CW15 seeds 2, 9, 15).
2. Landscape there (`an_land.py`, seeds 2 / 9 / 15, planning law W 1.5 + true law): moving the wrist 10-40 mm toward the cube
   from the first-contact stage raises the planning trajectory cost 57 -> 60-75 (the cube is pushed ahead, the pads do not
   wrap); adding jaw opening gives an occasional planning straddle at EQUAL cost (seed 2: 57.07 vs 57.30) -- a straddle alone
   earns nothing until it is combined with a lift, so the first-order pull toward it is ~0.
3. More blur is not better: W 2 / 3 straddle sooner on some seeds but the IP breaks (restoration failures 4 / 11 of 20) and
   straddles are lost; shape rounding (CI5) is worst (1 ever).  Anneal W 3 -> 1.5 (BS340 / BS380): the fresh IP start on the
   new model fails in restoration (14 / 11 of 20); 4 / 3 kept.  The geometry trade-off is not the issue; switching models
   inside the exploration is.
4. Conditioning.  With exact dynamics curvature the Hessian is indefinite on every iteration: inertia correction delta_w > 0 on
   98-100% of iterations, median 100-200 (capsule 50); the line search accepts alpha ~1 with one trial and almost no
   restoration at W <= 1.5, in the corner phase as elsewhere.  So the line search is NOT what stops the corner phase;
   ill-conditioning shows as tiny regularized steps (|d| ~0.002-0.006) everywhere.  Removing curvature (GN, weight 0-0.3)
   removes delta_w and finds straddles fast (GN 15/20 ever, 10-90 its) but then the line search collapses (alpha ~0.01,
   restoration, 11-18/20 IP failures) and straddles are lost (4-7 kept).  Switching GN -> exact mid-exploration (HESS_SCHED)
   also fails in restoration (13-17/20).  Weight 0.5 (CH05) = W 1.5 baseline in outcome (8 handed off) but straddles at
   30-145 instead of 160-230 its.
5. Patience is not the limit any more: cap 480 gives the same straddles on the same seeds at the same iterations; the other
   runs end by IP failure (4), cap without any response (6), or the stall rule after a PUSH response (6).
6. Easy vs hard seeds: decided by where the pads first touch.  Pooled over W 1-3: nearest pad past a vertical edge at arrival
   (< -2 mm) 1/19 straddle, on the edge (-2..3 mm) 3/20, inside the face 3-8 mm 8/18, > 8 mm 11/19.  Azimuth separation at
   arrival < 65 deg: 6/39, >= 65 deg: 17/37.  The start pose explains little (18/20 seeds start in a corner region of the
   cube's footprint; corr(approach angle, straddles over 16 arms) = -0.32): the IP's approach decides it.  A pad that lands
   on a vertical edge sits where both wrap directions are uphill.
7. Horizontal object viscosity in the IP (anchor the cube so pads can wrap) does not help (VH1 6, VH3 2, VA1 5 vs 8).

### 14.5 Stack / carry reweighting (full solves, capsule, A*, no closure; metric of the variant, re-judged with the base task)
0 solved of 70 (seeds 0-9 carry x 4 variants, 0-5 stack x 5 variants).  CCXYT (no stage xy weight): still drags A onto the goal xy (xy err < 4 mm
on 7/10, lift ~0).  CCZ10: 7/9 grasp and lift 25-57 mm but leave 21-39 mm xy error (base metric 1.3-2.2, worse than the push
plan's 0.6).  CCZ30: 6/8 lift 43-74 mm, xy error larger.  CCZ10XYT: two near-solves (s0 base metric 0.070: lift 81 mm, xy 5 mm;
s9 0.141), the rest push.  Stack: XYT knocks the capsule over beside B (4/6); Z10 / Z30 / Z100 lift 13-48 mm and stop 35-125 mm
from B.  Blocking confirmed: push plans end with A 35-55 mm from B's centre = touching B's side.
Carry first exploration (CC0, 10 seeds): 2 straddle (s2, s3); 8 end ONE / SAME with jaws at 5-15 mm and push fraction 0.7-1.0.

### 14.6 Proposed next methods (none run; user decides)
1. Make a straddle pay immediately (targets 14.4 item 2): planning-only lighter object or higher pad friction in the
   EXPLORATION model only (split-aware marker, as visc_patch now), so any opposed squeeze lifts at once and the IP feels a
   first-order pull toward opposition.  Census first (PLAN_MASS 0.3 / PLAN_MU x2), then full solves on the best.
2. Keep pads off vertical edges on arrival (targets item 6): a far-field law whose closest-feature map sends approaching pads
   to face interiors (e.g. far-field gap measured to the inscribed upright cylinder beyond ~1 cm, true gap within), keeping
   ncore W 1.5 near contact.  Census: arrival edge distance and straddles.
3. Speed, not rate: `--ip-hess 0.5` in the first exploration gives the same hand-offs at ~half the iterations; a full-solve
   test would show whether the freed budget converts more seeds.  Longer-term: curvature on the contact terms only (the
   dynamics curvature is what makes delta_w 100-200).
4. Deterministic diversity across fidelity cycles (different W per cycle excursion; the union over W arms covers 15/20 seeds
   vs 8 for the best single arm).  Borderline with "no multiple contact sequences" -> user decision.
5. Stack / carry: z-heavy weighting moves carry from the push basin to grasp + lift (partial lifts, one 0.070); the open
   problem is finishing the lift + carry.  Options: z-heavy + XYT on seeds 10-19 with a larger budget; whether goal
   reweighting is acceptable at all is the user's call.
6. Allegro bar: the thumb has ~1% of the fingers' signal at the default margin; a per-finger (thumb-only) larger far-field
   margin is the model-level fix to try.
All diagnostics finished 11:55; every allocation released.

## 15. Mechanism round 2026-11-26 afternoon (user: understand the landscape and the iterates on the cube; propose general fixes)

New session.  Everything is under `results/rg/` (logs, dumps `<label>_<seed>.pkl`, job files `w*.txt`); backups of every edited
script are `results/*_pre_{regpatch,stopfirst2,guardtau,planbest,yaw,sec15}*.bak`.  Offline tables: `scripts/an_geo.py`
(MuJoCo kinematics only, no JAX compile; run from the repo root).  Compute: three 16-core + one 12-core CPU allocations
(ice-bw-cpu / ice-cpu) and one H200, all requested with the user's go-ahead.

### 15.1 Code (all flags / environment variables off = the code before this section)

- `scripts/an_geo.py <dir> <label> <Task> [a:b] [--prof seed]`: per seed, the stage of closest two-jaw approach in the last
  first-exploration iterate: nearest cube feature of each pad sphere (F+-x / F+-y side face, Ev vertical edge, Et top edge,
  top, in = inside), TRUE-normal opposition, jaw-axis misalignment psi (jaw axis vs cube faces, in (-45, 45] deg), jaw openings
  and their slack to the cube's projected width, IP trace statistics.  Summary line: straddles (true normals, opp >= 0.3, both
  gaps < 6 mm) ever / at end, split by |psi0|, jaw collapses (both jaws < 10 mm), largest wrist-yaw change.
  `scripts/an_joints.py <labels>`: largest joint excursions of the first exploration (AllegroBarLift dumps).
- `scripts/lfddp_v_dump.py`:
  - `--ip-guard-tau T` (default: `--tau` = 0.05): relative true-law improvement that counts as the first exploration's RESPONSE
    under `--ip-guard 1`.  Before the response only the cap ends the exploration and the mistrust test is off; the `auto`
    hand-off is the iterate.
  - `--handoff-from autobest`: as `auto`, but when the true law has not responded the hand-off is the exploration's PLAN-BEST
    iterate (the latest read-out iterate whose plan metric p is within 0.5% of the lowest p), not the last iterate.  Logged as
    `plan_best = (it, p)` in `streams`; dump kind `pb`.
  - `STOP_FIRST_MULTI=1` (with `STOP_FIRST=1`): census of several seeds with one compile.
  None of this is in the bench copy (`lfddp_v_bench.py`) yet.
- `scripts/reg_patch.py` (`REG_Q`, `REG_V`, `REG_U`, `REG_F`, `REG_ANG`, `REG_ANGS`): diagonal metric for the IP's inertia
  correction (`Dxx = delta_w s_x`, `Dxw = delta_w s_w` instead of `delta_w I`); wraps `IpPasSolver._assemble`, nothing in the
  package is edited.  `scripts/ice_patch.py` (`ICE_MU`): table sliding friction `ICE_MU` (geom priority 1) in the lifted-IP
  planning model only (with `ROUND_SPLIT=1` or `ICE_SPLIT=1` the LFDDP / LPEC model keeps the true friction).  Both hooked into
  `scripts/plfv_dump.py`.
- `scripts/mech_tasks.py`: `GripperCubeLiftYaw{0,22,45}` (cube A at a fixed yaw relative to the jaw axis; Yaw0 = Aligned).
- `scripts/local_q.sh <jobfile> [P]`: `remote_q.sh` without srun (current node).

### 15.2 What the first exploration does on the cube (read from the stored section-14 dumps, `results/dg`)

All counts are first explorations of GripperCubeLift seeds 0-19 (A\*, cap 240 unless noted).  "Straddle" below = TRUE-normal
opposition >= 0.3 with both jaws within 6 mm (the census definition), evaluated on the IP iterate.

1. **The exploration is a barrier-driven drift on a flat cost.**  The IP objective stays at 56.71-56.75 (4 digits) from
   iteration 5 until the pads squeeze (CW15 seed 2; the same on every seed looked at): the task cost gives no signal.  The barrier
   parameter is 1e-3 on every trace row.  What moves the pads is the log barrier on the lifted normal forces (one term per
   contact and stage), i.e. each pad sphere is pulled toward ITS nearest point of the object with a pull ~ mu / (eps + gap); the
   cost only resists the resulting net push on the cube.  The inertia correction is active on 98-100% of the iterations
   (delta_w 100-200), steps are |d|_inf 0.003-0.006, and near contact the gaps close by ~5 micrometres per iteration (seed 2:
   2.5 -> 2.2 mm over iterations 80-140).
2. **With true normals the jaws collapse.**  CT0: in 14 of 20 seeds BOTH jaws end closed to < 10 mm (often ~2 mm) with both pads at
   the same vertical edge or face: closing a jaw is the cheapest way to bring its pad closer to the nearest feature.  0 straddles.
   With blurred normals the collapse is rarer (CW1 5, CW15 3, later arms with the stricter response threshold 0-2).
3. **The stall rule ends most blurred-normal explorations 20 iterations after a spurious response.**  When the two pads reach the
   two vertical edges of the near face they pinch the cube slightly: the plan metric and the true metric both fall from 0.638 to
   0.585-0.605 (a ~3 mm lift, 5-8%).  That is a RESPONSE for A-1 (tau 0.05); the next tau-relative improvement never comes, and the
   exploration is handed off (incumbent) exactly 20 iterations later:

   | Arm | ended by stall after that response | cap, no response | of which IP stopped itself |
   |---|---|---|---|
   | CT0 (true normals) | 1 | 19 | 4 |
   | CW1 (W 1) | **14** (iterations 105-190) | 6 | 2 |
   | CW15 (W 1.5) | 8 (+2 at the cap) | 10 | 4 |
   | CW15L (W 1.5, cap 480) | 12 | 8 | 7 |

   The slide was still progressing when it was cut: CW1 seed 6 (cube aligned to 2 deg) had both pads on the vertical edges with
   2-3 mm of jaw opening missing and the opposition rising when it was ended at iteration 155; CW1 seed 2 (not cut) completed a
   face-to-face straddle at iteration 225-240.  This is why cap 480 changed nothing in 14.4 item 5.
4. **W > 1 reverses the normal's rotation around every vertical edge.**  `n = unit((1 - W) n_true + W n_round)` along a path
   at 2 mm from the cube, from the middle of the near face around the edge to the middle of the side face (azimuth of the
   planning normal, deg; computed from the `one_ncore` formula):

   | path s (mm) | region | true | W 1 | W 1.5 | W 2 |
   |---|---|---|---|---|---|
   | 0 / 15 / 25 | near face | 0 / 0 / 0 | 0 / 24 / 37 | 0 / 36 / 53 | 0 / 45 / 64 |
   | 27 / 31 / 35 | edge | 15 / 45 / 75 | 40 / 45 / 50 | 51 / 45 / 39 | 61 / 45 / 30 |
   | 37.5 / 47.5 / 62.5 | side face | 90 / 90 / 90 | 53 / 66 / 90 | 38 / 54 / 90 | 26 / 45 / 90 |

   W 1 is monotone (about 1.3-1.5 deg per mm everywhere).  W 1.5 turns backwards by 15 deg over the 12 mm of the edge and only
   regains its pre-edge value 9 mm along the side face (W 2: 38 deg, 18 mm).  The W 1.5 stall "both pads on the two vertical
   edges of one face" (14.4 item 1) is this local optimum; it also explains why W 2 / 3 are worse.
5. **Gauss-Newton "straddles" are not physical.**  CH0 iterates have inf_pr 1e2-1e3, steps |d| of 10-1000 with alpha ~0, pads
   inside the cube by 6-24 mm and the cube displaced 37-250 mm.  The 15/20 "ever" of 14.4 and the large yaw motions of those runs
   are artefacts of infeasible iterates.
6. **Rotational joints are not used.**  Wrist yaw changes by < 1 deg (median over seeds) in every exact-curvature arm, cube and
   capsule.  AllegroBarLift (ABa dumps, `scripts/an_joints.py`): during the first exploration the wrist translates 80-120 mm
   while the 16 finger joints move 1-6 deg (seeds 1-5; the witness needs ~80 deg on thj3).  At the measured thumb distance
   (30-40 mm) the barrier pull is mu / gap ~ 0.03 per stage, which with delta_w ~ 150 gives ~5 deg in 160 iterations: the
   thumb's closing rate is the same crawl as item 1, about 15 times too slow for the cap.

### 15.3 New first-exploration censuses (`results/rg`, seeds 0-19, one compile per 5 seeds)

Unless noted: GripperCubeLift, B-ii split, `ncore`, A\*, exact curvature.  "Straddle" as in 15.2 (true normals), on the IP iterate.
IP failed = the IP stopped itself (status 5 / 6, restoration) before the cap.

| Label | Change against the reference | Straddle ever / at end | IP failed | Reading |
|---|---|---|---|---|
| CT0 / CW1 / CW15 (ref, 14.4) | true / W 1 / W 1.5, tau 0.05, cap 240 | 0 / 4 / 9 | 4 / 2 / 4 | re-counted with `an_geo.py`: same as 14.4 |
| **GW1** | W 1, `--ip-guard-tau 0.3`, cap 400 | **12 / 11** of 19 (\|psi\| >= 17 deg: 5/7, < 17: 7/12) | 9 of 15 | no early stall: 3x the straddles of CW1; first straddle at iterations 110-380 |
| **Y0** | GW1 flags, cap 240, cube yaw-ALIGNED to the jaws | **10 / 10** of 20 | 4 | a flat face square to the gripper is not a dead end; straddles at 160-235, four more runs within 1.5 mm of jaw opening at the cap |
| Y45 | same, cube at 45 deg | 7 / 4 of 20 | 2 | 10 of 20 end with the pads on the two faces ADJACENT to the near vertical edge (opposition 0): the corner-first approach is the harder case |
| RJ1 | GW1 flags, cap 240, jaw-command weight 100 (`GripperCubeLiftRJ100`) | 9 / 7 of 19 | 9 | jaws stay open, no collapse, not better than GW1 / Y0 |
| MU2 / MU1 | GW1 flags, cap 240, `--ip-mu 1e-2` / `1e-1` | 9 / 5 and 4 / 3 | 20 / 20 | 10x barrier: straddles at 40-70 iterations, but every run ends in restoration failure (penetrations, cube thrown 15-150 mm) |
| ICE1 | GW1 + `ICE_MU=0.05` (slippery table in the IP model) | 4 / 2 of 13 | 10 of 10 | negative: the IP breaks |
| RA | CW15 + `REG_ANG=0.05 REG_ANGS=0.05` (inertia correction in "metres at a 5 cm lever" for hinge joints) | 2 / 2 | 1 | negative; wrist yaw still moves < 1 deg (median) |
| RF4 / RU / TU | CW15 or CT0 + `REG_F=1e-4` (lifted forces nearly unregularised), RU / TU also states 1e-4 | 0 of the 11 runs that finished | 11 of 11 | negative: delta_w climbs to 1e5-1e7 and the IP fails within 50-100 iterations.  The indefiniteness is the state-force coupling of the lifted dynamics; removing the regularisation of one side makes the solver raise delta_w by the same factor |
| PU / PA | capsule with the RU / RA metric | 17 of 19 / 18 of 20 (PT: 20) | 0 | no gain on the capsule either |
| CCG | GripperCapsuleCarry, `--ip-guard-tau 0.9`, cap 240 (no response-based end) | 3 / 3 of 9 | 2 | the IP iterate itself turns into a push (plan metric 1.7 -> 0.6, capsule moved 75-115 mm, jaws closed to 2 mm in 4 runs): the push basin is in the planning model, not only in the hand-off rule |

Two more facts from these runs:

- **A straddle is transient in the blurred model.**  After the pads round the corners the plan metric sits at ~0.575 (the blurred
  model does not lift the cube: the squeeze does not turn into a lift at sigma 1 with radial normals), and 30-100 iterations later
  the IP degrades (p back to 0.63-0.70, then restoration failure): GW1 seeds 0, 10, 15.  A longer cap alone therefore loses
  straddles (as N3 did in section 1); the hand-off has to come from the plateau, not from the last iterate.
- **Larger barrier / less curvature / less friction all trade speed for IP failures.**  MU2, MU1, ICE1 (and GN, CH05 in 14.4) reach
  straddles 3-5x sooner and then fail in restoration.  The exploration's bottleneck is the robustness of the IP when the pad
  forces start to grow, not the lack of a path.

Later census rows (same conventions): **GW1 final 15 / 13 of 20** (\|psi\| >= 17 deg 6/8, < 17 deg 9/12; IP failed 9; median 394
iterations).  **GH1** = GW1 + `--ip-hess 0.5`: **16 / 13 of 20**, IP failed 10, median 239 iterations (same straddles in ~60% of
the iterations).  Y22 (cube at 22.5 deg, cap 240): 4 / 2 of 20 with 13 jaw collapses: the outcome is not monotone in the cube's
yaw (Y0 10, Y22 4, Y45 7 at cap 240); it depends on how the approach direction meets the faces, not on jaw alignment as such.

### 15.4 Full-solver runs (V15 flags + A\*, `ncore` split, seeds 0-19 unless noted; rows in `results/rg/logs`)

Arms (all `--ip-guard 1 --ip-guard-tau 0.3`; they differ in what the first exploration hands to LFDDP):

| Label | W | cap | hand-off when the true law has not responded by 30% | other |
|---|---|---|---|---|
| NSG1 / NSG15 | 1 / 1.5 | 240 | `auto`: the last IP iterate, gapped | |
| NSB1 | 1 | 400 | `autobest`: the plan-best iterate, gapped | |
| NSI1 | 1 | 240 | `incumbent` (stopped after 5 seeds: 1/5, 50 min per miss) | |
| **NSS1** | 1 | 240 | `autosim`: smoothed-law simulation of the last iterate's controls (a consistent trajectory) | |
| NST1 | 1 then true | 330 | `autobest` | `BLUR_SCHED=1:240`, `ROUND_G=0.001`: IP restarted on true normals from the iterate at iteration 240 |
| **NSU1** | 1 then true | 320 + 100 | `autobest` | `BLUR_SCHED=1:320:100`: at iteration 320 or when the blurred-model IP stops itself, restart on true normals from the PLAN-BEST iterate, 100 more iterations |
| NSX1 | 1 | 400 | `autobestsim`: simulation of the plan-best iterate's controls | |
| **NSH1** | 1 | 400 | `autobestsim` | `--ip-hess 0.5` in the first exploration |
| PG3 / PB3 / PS3 | capsule, no blur | 160 | `auto` / `autobest` / `autosim` | regression check of the hand-off on the capsule |

Results: the table printed by `python3 scripts/an_rows15.py` (pasted in 15.6 with the state at the end of the session).

Hand-off class against outcome (`scripts/an_xtab.py`; class of the first exploration's last iterate, or of the plan-best iterate):

| Arm | straddle handed off -> solved | of those, wrist z < 62 mm (both pad spheres beside the cube) | wrist z >= 62 mm (only the lower sphere on the face) | no straddle handed off -> solved |
|---|---|---|---|---|
| NSG1 (gapped iterate) | 10 -> 6 | 5 of 6 | 1 of 4 | 10 -> 2 |
| NSB1 (gapped plan-best, cap 400) | 12 -> 6 (of 16 at the time) | 4 of 4 | 2 of 8 | 4 -> 1 |
| NST1 (true-normal restart at 240) | 9 -> 7 (of 18) | 6 of 6 | 1 of 3 | 9 -> 1 |
| **NSS1 (simulated iterate)** | **13 -> 11** (of 22) | 8 of 8 | 3 of 5 | 9 -> 4 |

Readings:
1. Removing the early stall alone (NSG1) triples the straddles but not the solves (8/20 vs NS 7/20): LFDDP started from the
   GAPPED hover iterate declares convergence within 1-20 iterations (events `converged-boost 1`, `converged-sharpen 2, 3, 4`) on 4 of
   10 straddles.  The same iterate handed over as a consistent smoothed-law simulation of its controls converts 11 of 13.
2. A straddle with the wrist low converts in every arm (23 of 24 over the four arms); the losses are straddles with the wrist
   25-30 mm above its floor (only one pad sphere per jaw on the face, the other above the top edge) and runs without a straddle.
3. W 1.5 is not better than W 1 once the stall is removed (NSG15 3/12 on seeds where NSG1 solved 5): the edge reversal of 15.2.
4. The capsule keeps its rate with the simulated hand-off (PS3 20/20) and loses one seed with the gapped ones (PG3 9/10, PB3 19/20):
   the hand-off change is safe there, the gapped iterate is the weaker choice on both objects.

### 15.5 What the cube solve consists of, where it is lost, and the proposed fixes

**The solve, stage by stage** (evidence in 15.2-15.4):

| Stage | What drives it | Where it was / is lost |
|---|---|---|
| 1. Approach | IP barrier on the lifted normal forces: each pad sphere drifts to its own nearest point; the cost is flat | true normals: both jaws close onto the same feature (14/20) |
| 2. Around the object | the same drift, plus the cost of the net push; needs a contact normal that turns along the surface (capsule, or box with W 1 radial normals) | W > 1 turns the normal backwards at every vertical edge; the slide takes 110-380 iterations on the cube (capsule 30-150) and was cut by the stall rule 20 iterations after a 5-8% pinch response (14/20 at W 1) |
| 3. Hover straddle | plateau of the blurred model (plan metric ~0.575); nothing lifts yet | transient: 30-100 iterations later the blurred-model IP degrades and fails in restoration (9-10 of 20 with cap 400) |
| 4. Hand-off | LFDDP on the true normals | from the gapped iterate LFDDP "converges" at once on 4 of 10 straddles; a consistent simulated start converts 11 of 13 |
| 5. Squeeze and lift | LFDDP / cycles / LPEC | straddles with the wrist 25-30 mm high (one pad sphere per jaw on the face) convert 3 of 5; with the wrist low 8 of 8 |

**Fixes tested this session, in the order I would adopt them** (cube lift, seeds 0-19 unless noted; old best NS 7/20, NSW15 8/20;
none has seen the gate, and none is in the bench driver yet):

| # | Change | Kind | Evidence | Status |
|---|---|---|---|---|
| F1 | First exploration ends only on a MEANINGFUL true-law response (`--ip-guard-tau 0.3`) or its cap | solver logic | straddles 4 -> 15 of 20 (census GW1, cap 400); aligned cube 10/20 at cap 240 | necessary, not sufficient (NSG1 8/20) |
| F2 | W 1, never above | planning model | monotone normal only at W <= 1 (15.2 item 4); NSG15 3/12 where NSG1 5/12 | replaces W 1.5 |
| F3 | Hand over a CONSISTENT trajectory (`autosim`: smoothed-law simulation of the iterate's controls) | solver logic | NSS1 10/20 and 7/20 on seeds 20-39 (NS 7/20 and 5/20, NSW15 8/20 and 6/20); capsule 20/20 | simplest setting: F1 + F2 + F3 |
| F4 | Two-stage exploration: blurred normals until iteration 320 or until the blurred-model IP stops itself, then the IP restarts on TRUE normals from the plan-best iterate for 100 iterations (`BLUR_SCHED=1:320:100`) | planning-model homotopy inside the exploration | NSU1 12/20 (NS 7/20, NSS1 10/20); solves seeds 0, 9, 12 that F3 misses, loses 17 | best arm of the session; 3 compiles per process; seeds 20-39 not run |
| F5 | Half dynamics curvature in the first exploration (`--ip-hess 0.5`) with cap 400 and the plan-best simulated hand-off (`autobestsim`) | solver | census GH1 16/20 straddles in 60% of the iterations; NSH1 10/20, incl. seeds 10, 12, 13; the same without half curvature (NSX1) 10/16 | about equal to F3 in count, different seeds |
| F4+F5 | NSV1 = F4 + `--ip-hess 0.5` + `autobestsim` | | NSV1 11/20 | not additive: below F4 alone |

The arms solve partly different seeds: the union of NSS1, NSU1, NSH1 and NSV1 is 15 of 20 (never solved: 1, 4, 5, 14, 16; seed 4
only by NSG15).  The combination NSV1 did not add them up.

**Falsified this session** (do not re-run): rescaling the inertia correction (forces / states / angular units: RF4, RU, TU, RA,
PA, PU, ABq); a larger barrier (MU1, MU2); a slippery table in the exploration model (ICE1); stiff jaws (RJ1); W 1.5 with the
stall removed (NSG15); a longer cap with the last-iterate hand-off (GW1: straddles are lost to IP failure); the incumbent hand-off
(NSI1); a true-normal restart at a fixed iteration from the last iterate (NST1 8/20 = NS).  Also retracted: "Gauss-Newton finds
straddles" (15.2 item 5) and my own first reading that straddles need a yaw-misaligned cube (the aligned cube straddles 10/20
once the stall is removed).

**Open problems and proposals not yet run**, most valuable first:

1. *Port F1-F5 to `lfddp_v_bench.py` and run the gate* (`scripts/gateA.sh`).  Risks to watch: F1 lengthens the first exploration
   on tasks whose first response is a weak push (guard bound on knob 12/20, PushBox2d 6/6 under tau 0.05); F3 changes every
   iterate hand-off (PushBox2d 3/6, knob 1/20 under A\*).  F4 only acts when a blur is configured.
2. *When to leave the blurred stage.*  Straddles form at 110-380 iterations and decay 30-100 iterations later; F4's "or when the
   IP stops itself" catches the decay only after the fact.  A plan-metric plateau rule does NOT work: replayed on the stored
   streams ("p not improved by 0.5% over 40 iterations after a >= 5% drop") it fires before the straddle has formed in 7 of 15
   firings on GW1 and 5 of 14 on Y0, because p creeps by ~2% while the pads round the corners (it does fire cleanly on GH1: 5 of
   5, but only on 5 of 20 runs).  The plan metric does not mark the straddle.  What remains: the plan-best iterate at the cap / at
   IP failure (F4 as implemented), or a second-stage restart tried at two or three fixed iterations with the best outcome kept
   (cheap: 100 iterations each) -- the latter is a small multi-start, so it needs the user's agreement.
3. *Wrist height at the straddle* (5 of 13 straddles in NSS1; they convert 3 of 5).  Candidates: (a) horizontal-only blur for side
   contacts (`ncyl` / vaxis mode) so that a pad above the cube's mid height gets no downward, table-supported force component from
   the blur: rerun NSv under F1 + F3 (the old NSv 5/20 was under the early stall); (b) leave it to F4, whose true-normal stage
   already converts three of these seeds.
4. *IP robustness when the pad forces start to grow* is what limits exploration speed: every faster variant (barrier x10,
   Gauss-Newton, slippery table) reaches straddles 3-5 times sooner and then fails in restoration; only half curvature keeps
   enough robustness (IP failed 10/20 vs 9/20).  Proposal: a curvature-weight sweep 0.3 / 0.5 / 0.7 with the plan-best hand-off
   (failures then cost nothing), and for the restoration failures themselves the FA-3 remedy of section 9 (restart from the
   plan-best iterate with the regularisation raised) which F4's stage switch now provides a hook for.
5. *Remaining no-straddle seeds* (5, 16 in every arm; 1, 4, 14 in most): jaws collapsed or pads on two adjacent faces
   (opposition 0, the Y45 pattern).  These are the cases where the drift's "nearest feature per pad" rule has no downhill path
   even with radial normals.  No tested fix; the adjacent-face case is a pinch across one vertical edge, where W 1 normals are
   90 deg apart and stay so.
6. *Carry / stack.*  CCG shows the push is the planning model's own optimum (plan metric 1.7 -> 0.6 by pushing), so no hand-off
   rule fixes it; CCS / KCS with F1 + F3: 0/10 and 0/10 (15.6).  The capsule LIFT works because lifting has no one-sided partial solution.
   Proposals, both need a decision by the user because they change what the exploration optimises: (a) a two-stage COST in the
   first exploration (z-heavy weights as in 14.5, true weights from the hand-off on: 14.5 kept the variant weights to the end,
   which is why its grasps stopped short in xy); (b) a slippery support in the exploration model only (pushes cannot be stopped at
   the goal without enclosing the object), which needs item 4 first: ICE1 at friction 0.05 broke the IP on the plain lift.
7. *Allegro bar.*  The fingers arrive by wrist translation (80-120 mm) while the joints move 1-10 deg; the thumb needs ~80 deg.
   At its distance the barrier pull gives ~5 deg per 160 iterations, so the thumb is about 15 exploration lengths away; angular
   units for the inertia correction change nothing (ABq 0/10, thumb 7-10 deg), F1 + F3 with cap 240: ABs 0/10.  The cube
   fixes do not transfer by themselves: the Allegro problem is the drift RATE of a far contact, not the hand-off.  Proposals:
   (a) measure the thumb's closing rate against `--ip-hess` (0.5, 0.3) and the cap on one H200 before any full solve (census
   with `an_joints.py`); (b) a far-field pull that does not decay as 1 / gap for robot-object pairs (the tail gives a pad at 35 mm
   one tenth of the pull of a pad at 3 mm, so the wrist serves the near fingers first); this is a contact-law change at coarse
   levels only and needs the same gate as any law change.

### 15.6 Final state (2026-11-26 16:50; every run finished, all allocations released)

| Label | Task | s0-19 solved | old best on the same seeds | s20-39 solved | old on the same seeds | lifted (r < 0.3), all seeds | median its (solved) | solved seeds 0-19 |
|---|---|---|---|---|---|---|---|---|
| ABq | AllegroBarLift | 0/10 | - | - | - | 0/10 | - | [] |
| ABs | AllegroBarLift | 0/10 | - | - | - | 0/10 | - | [] |
| CCS | GripperCapsuleCarry | 0/10 | - | - | - | 0/10 | - | [] |
| KCS | GripperCubeCarry | 0/10 | - | - | - | 0/10 | - | [] |
| NSB1 | GripperCubeLift | 9/20 | NS 7/20, NSW15 8/20 | - | - | 10/20 | 471 | [2, 3, 6, 7, 8, 11, 13, 18, 19] |
| NSG1 | GripperCubeLift | 8/20 | NS 7/20, NSW15 8/20 | - | - | 9/20 | 505 | [2, 6, 7, 8, 11, 13, 17, 18] |
| NSG15 | GripperCubeLift | 3/12 | NS 3/12, NSW15 4/12 | - | - | 3/12 | 296 | [4, 10, 11] |
| NSH1 | GripperCubeLift | 10/20 | NS 7/20, NSW15 8/20 | - | - | 10/20 | 314 | [2, 3, 6, 8, 10, 11, 12, 13, 15, 19] |
| NSI1 | GripperCubeLift | 1/5 | NS 1/5, NSW15 1/5 | - | - | 1/5 | 296 | [15] |
| NSS1 | GripperCubeLift | 10/20 | NS 7/20, NSW15 8/20 | 7/20 | NS 5/20, NSW15 6/20 | 19/40 | 280 | [2, 3, 6, 7, 8, 11, 15, 17, 18, 19] |
| NST1 | GripperCubeLift | 8/20 | NS 7/20, NSW15 8/20 | - | - | 8/20 | 365 | [2, 3, 6, 8, 11, 15, 18, 19] |
| NSU1 | GripperCubeLift | 12/20 | NS 7/20, NSW15 8/20 | - | - | 12/20 | 459 | [0, 2, 3, 6, 7, 8, 9, 11, 12, 15, 18, 19] |
| NSV1 | GripperCubeLift | 11/20 | NS 7/20, NSW15 8/20 | - | - | 11/20 | 345 | [0, 2, 3, 6, 8, 10, 11, 12, 13, 15, 19] |
| NSX1 | GripperCubeLift | 10/16 | NS 7/16, NSW15 6/16 | - | - | 10/16 | 440 | [2, 6, 7, 8, 9, 11, 15, 17, 18, 19] |
| PB3 | GripperCapsuleLift | 19/20 | PAf 20/20 | - | - | 19/20 | 164 | [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] |
| PG3 | GripperCapsuleLift | 9/10 | PAf 10/10 | - | - | 9/10 | 169 | [0, 1, 2, 3, 4, 6, 7, 8, 9] |
| PS3 | GripperCapsuleLift | 20/20 | PAf 20/20 | - | - | 20/20 | 165 | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] |

Statistics: at n = 20 a difference of 4-5 solves is not firm (12/20 vs 8/20: Fisher p ~ 0.34; NSS1 pooled 17/40 vs NS 12/40 and
NSW15 14/40: p ~ 0.35 / 0.6).  What is firm is the census: straddles 4 -> 15 of 20 from F1 (p = 0.001).  The hand-off
cross-tab of 15.4 (11 of 13 vs 6 of 10 straddles converted) points the same way but is not significant on its own (p ~ 0.34).  T2 (>= 10/20 without closure) is met on seeds 0-19 by NSS1, NSH1, NSV1 and NSU1 and NOT confirmed on seeds
20-39 for the one arm that was run there (NSS1 7/20).  NSU1 has no confirmation seeds yet.  Nothing was adopted; no gate was run.
Carry (CCS, KCS) and AllegroBarLift (ABq, ABs) stay at 0.
