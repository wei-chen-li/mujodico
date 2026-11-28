# Staged exploration, patient re-exploration and effort-scaled discovery (plan, 2026-11-26 evening)

Status: **run 2026-11-26 night; results in `HANDOFF_staged_exploration_results.md`.** (Originally: nothing in sections 4-9 had been run.) The evidence in section 1 is from the 2026-11-26 afternoon session;
its log is section 15 of `HANDOFF_curvature_and_patience.md` (same folder).

All paths are relative to this folder (`mujodico/docs/handoff_2026-11-25_mech/`) unless they start with `../`.
Task conventions as before: `GripperCubeLift` / `GripperCapsuleLift`, real start, 50 steps of 0.05 s, all-zero controls,
success = true-law metric < 0.01. "Straddle" = both jaws within 6 mm of the object with TRUE-normal opposition >= 0.3.

## 0. Summary

What the last session established, in four sentences. The first exploration is a drift driven by the IP's barrier on the
lifted contact forces, on a cost that is flat to four digits; with radial planning normals (W 1) that drift does carry the
pads around a cube, but slowly (110-380 iterations). It was being cut by the stall rule after a 5-8% pinch response; with
that removed a straddle exists at the end of the exploration in 13 of 20 seeds. A straddle that is handed to the next stage
converts 85-100% of the time, provided the hand-off is a consistent trajectory or a second IP stage on the true normals does
the squeeze. So the best arm solves exactly the seeds that hand off a straddle (12 of 20), and everything the solver does
after a failed round 0 (a median 2100 further iterations) converts almost nothing.

This plan has five workstreams:

| | Workstream | Kind | Main change | Target of the change |
|---|---|---|---|---|
| R | Consolidate the recipe | validation | confirm the two-stage recipe on 40 seeds, port it to the bench driver, run the gate | make the 12/20 real and adoptable |
| X | Patient re-exploration | solver | when round 0 has not produced a meaningful response, explore again with the first-exploration rules (other curvature weight) instead of 80-iteration Gauss-Newton excursions | the 8 of 20 runs without a straddle at the first hand-off; cost of a miss |
| D | Discovery ceiling | diagnostics, then solver | anatomy of the IP's self-termination; jaw collapse; exploration speed | the 3 seeds no setting reaches (1, 4, 14) |
| C | Carry and stack | diagnostics first | does a z-first discovery survive the return of the true weights (zero-code test on stored plans) | the push basin |
| A | Allegro | cost scaling in discovery | control-effort weights scaled in the first exploration so that the barrier can pay for joint travel | thumb closure |

X is the main bet for the cube. A is a new hypothesis with supporting numbers and a cheap test. C starts with a test that
needs no code. R is required before anything is adopted.

## 1. Evidence this plan rests on

Numbers are GripperCubeLift, seeds 0-19, unless noted. Arm labels are those of section 15.

**Discovery, selection, conversion per arm** (`scripts/an_geo.py`, `scripts/an_xtab.py`):

| Arm | Settings beyond `--ip-guard-tau 0.3`, W 1 | Straddle ever | Straddle handed off | Solved |
|---|---|---|---|---|
| NS / NSW15 (before) | tau 0.05; W 1 / 1.5 | 4 / 9 | - | 7 / 8 |
| NSG1 | cap 240, last iterate (gapped) | 12 | 10 | 8 |
| NSS1 | cap 240, simulated last iterate (`autosim`) | 12 | 10 | 10 (7/20 on seeds 20-39; NS 5, NSW15 6) |
| NSB1 | cap 400, plan-best iterate (gapped) | 15 | 13 | 9 |
| NSH1 | cap 400, `--ip-hess 0.5`, simulated plan-best | 16 | 12 | 10 |
| NSU1 | two stages: blur to 320, then true normals from the plan-best iterate, 100 its | 12 | 12 | **12** |
| NSV1 | NSU1 + `--ip-hess 0.5` + simulated hand-off | 15 | 10 | 11 |

Other facts used below:

1. Conversion of a handed-off straddle: NSU1 11 of 12, NSH1 10 of 12, NSV1 10 of 10, NSS1 13 of 19 (40 seeds), NSG1 6 of 10.
   Without a straddle: 1 of 8, 0 of 8, 1 of 10, 4 of 21, 2 of 10.
2. Straddles with the wrist 25-30 mm above its floor (one pad sphere per jaw on the face): NSS1 converts 4 of 9, the two-stage
   NSU1 6 of 7. Wrist low: 9 of 10 and 5 of 5.
3. Hand-off selection is not the lever. Six rules on the solver's own plan metric p and true read-out r were replayed on 118
   stored explorations (`scripts/an_select.py`): every one hands off a straddle in 71-73 of the 86 runs that ever had one;
   "last iterate" is as good as "plan-best".
4. Two curvature weights reach different seeds. Straddle at the END of the first exploration (cap 400): `--ip-hess 1`
   (GW1) 13 seeds, `--ip-hess 0.5` (GH1) 13 seeds, union **17** (neither: 1, 4, 14). Part of this is run-to-run variation:
   NSU1 and GW1 share stage 1 on paper and still differ on seeds 5, 16, 17.
5. Of NSU1's 8 misses (1, 4, 5, 10, 13, 14, 16, 17), six have a straddle at the end of GW1 or GH1 (5, 10, 13, 16, 17).
6. What a miss costs: over the session's cube arms, solved runs take a median 371 iterations and 411 s, missed runs 2500
   iterations and 1225 s. 62 of 89 solves needed no fidelity cycle, 26 used cycles, 3 an accepted LPEC round.
7. Code facts about what follows a failed round 0 (`scripts/lfddp_v_dump.py`, V15 flags): a cycle's coarse excursion starts
   from the smoothed simulation of the incumbent, is capped at `--warm-ip` = 80 iterations, uses `--ip-hess-cycle 0`
   (Gauss-Newton) and the usual stall guard. The cube's slide needs 110-380 iterations, and Gauss-Newton iterates on this
   task are infeasible (section 15.2 item 5). In the NSU1 configuration (`ROUND_G=0.001`) the excursions also run on TRUE
   normals, where the cube has no slide at all.
8. IP self-termination (restoration failure) ends 9 of 20 explorations at cap 400 with full curvature and 10 of 20 with
   half; every faster variant (barrier x10 / x100, Gauss-Newton, slippery table) ends 100% that way.
9. Jaw collapse (both jaws < 10 mm on one feature): 14 of 20 with true normals, 1-2 of 20 with W 1 at cap 400, 13 of 20 for
   the cube fixed at 22.5 deg at cap 240. Seeds 4, 5, 10, 14 collapse in several arms.
10. Carry: with no response-based end (CCG) the IP iterate itself becomes a push (plan metric 1.7 -> 0.6, jaws closed to
    2 mm): the push is the planning model's optimum. CCS / KCS with the new first-exploration rules: 0/10, 0/10. Stored
    z-heavy runs (section 14.5, `results/dg/plans/CCZ10_*`): 7 of 9 grasp and lift 25-57 mm, then stop short in xy because
    the variant weights were kept to the end.
11. Allegro bar (`ABa`, `ABs` dumps): at the end of the first exploration the thumb commands are 0.07-0.15 rad on four of six
    seeds and 0.3-0.5 rad on the two seeds whose thumb got closest; the witness needs about 1.4 rad. Control-effort cost
    summed over the plan: wrist translation of 10 cm 0.003-0.009, thumb 0.003-0.10, other fingers 0.001-0.06. The barrier's
    whole budget for bringing one contact from 35 mm to 2 mm is mu x stages x log(35/2) = 1e-3 x 75 x 2.9 = 0.2.
    Rescaling the inertia correction for hinge joints changed nothing (ABq 0/10).

## 2. Constraints and design rules

User constraints (unchanged): no random sampling, no informed initial guesses, no windows or subgoals, no explicit search
over contact sequences, no cost term that prescribes which geoms touch. Items that need the user's decision before they
run are marked **(decision)** and collected in section 10.

Rules taken from the last session:

| Rule | Evidence |
|---|---|
| Split every arm into discovery (straddle at hand-off), conversion (solved given a straddle) and cost of a miss. Solve counts alone hid three reversals. | section 15.4 |
| A claim about solve rate needs 40 seeds; 20 seeds separate arms only through the census. | 12/20 vs 8/20 has p = 0.34; census 15/20 vs 4/20 has p = 0.001 |
| Replay a selection or trigger rule on stored streams before building it. | the plateau trigger looked obvious and fires early in half the runs |
| Check that an iterate is feasible before reading its geometry. | Gauss-Newton "straddles" were artefacts |
| A change that speeds the exploration must be judged on IP failures as well as straddles. | barrier x10: straddles at 40-70 iterations, 20/20 IP failures |
| One variable per arm; the combination arm is run last. | NSV1 (three changes at once) is below NSU1 |
| Duplicate flags on a job line: the FIRST one wins. | the first Allegro launch silently kept `--handoff-from auto` |
| Nothing is adopted without seeds 20-39 and the old-example gate. | unchanged |

## 3. Goals, metrics, statistics

Reported for every full-solver arm: the table of `scripts/an_rows15.py` (old arms counted on the same seeds), the cross-tab
of `scripts/an_xtab.py`, and median iterations and time of solved and of missed runs.

| Target | Number |
|---|---|
| T1 Cube lift, no closure, recipe after workstream X | >= 26/40 on seeds 0-39 (today NSU1 12/20 on 0-19; old best 14/40); stretch 30/40 |
| T2 Cost of a miss | median iterations of missed cube runs <= 1200 (today 2500) |
| T3 Capsule lift | >= 36/40 kept (today 37/40 with A\*, 20/20 on seeds 0-19 with the simulated hand-off) |
| T4 Old examples with every adopted change | gate >= 88/90, knob 20/20, AllegroPen 2/2, AllegroCube 2/2, median time within +10% |
| T5 Capsule carry | first solves: >= 3/10 (today 0/70 over all variants) |
| T6 AllegroBarLift | thumb within 6 mm of the bar at the end of the first exploration in >= 6/10; first solves >= 2/10 |

Statistics: 26/40 against 14/40 has p = 0.013 (Fisher, two-sided); 22/40 against 14/40 has p = 0.11 and would not be a
confirmed gain. Paired seeds throughout. Do not pool an arm chosen on seeds 0-19 with its own selection seeds when quoting p.

## 4. Workstream R: consolidate the recipe

### 4.1 The two recipes

| Name | Environment | Flags (after the V15 set) | Seen so far |
|---|---|---|---|
| S1 (simple) | `ROUND_SPLIT=1 ROUND_MODE=ncore ROUND_G=1 ROUND_GJ=0` | `--ip-guard 1 --ip-guard-tau 0.3 --ip-cap-first 240 --handoff-from autosim` | NSS1 10/20, 7/20; capsule 20/20 |
| S2 (two-stage) | `ROUND_SPLIT=1 ROUND_MODE=ncore ROUND_G=0.001 ROUND_GJ=0 BLUR_SCHED=1:320:100` | `--ip-guard 1 --ip-guard-tau 0.3 --ip-cap-first 330 --handoff-from autobest` | NSU1 12/20 |

In S2 the run's own planning model has true normals (`ROUND_G=0.001` is below the blend threshold); the blur exists only
in the first stage of the first exploration. S2 compiles three planning models per process (about 3 minutes more).

### 4.2 Experiments

| Id | Run | Compute | Pass |
|---|---|---|---|
| E-R1 | S2 on seeds 20-39 (label NSU1, `full_c.jsonl`) | 1 allocation, 1.5 h | >= 10/20; pooled with 0-19 >= 22/40 |
| E-R2 | S2 with `--handoff-from autobestsim` (one variable), seeds 0-19 | 1 allocation | conversion of handed-off straddles >= 11/12; decides the hand-off of S2 |
| E-R3 | Capsule, S1 flags without the ROUND variables, seeds 20-39 (label PS3) | 30 min | >= 17/20 (A\* had 17/20) |
| E-R4 | Port to `../handoff_2026-11-23_bench/scripts/lfddp_v_bench.py` (section 4.3), regression checks | interactive | checks of 4.3 |
| E-R5 | Gate: `scripts/gateA.sh` with `EXTRA="--ip-guard-tau 0.3"` (G1) and `EXTRA="--ip-guard-tau 0.3 --handoff-from autosim"` (G2) | 1-2 H200 + CPU, 2 h | T4, each separately |

### 4.3 Port (bench copy; back up to `results/lfddp_v_bench_pre_stage.py.bak` first)

The dump driver holds six changes that the bench driver lacks. In dependency order:

1. `--ip-guard-tau T`: threshold of the first exploration's RESPONSE (`explore`, the `rpg_` test).
2. Read-out iterate store `_pb` and `_plan_best` (per round), `streams[...]['plan_best']`.
3. `start_point` modes `planbest`, `planbestsim`; `--handoff-from autobest | autobestsim`.
4. `BLUR_SCHED=W:K` (second planning model `lms_hi`, marker + 2e-9) from the section-14 work, if the bench copy lacks it.
5. `BLUR_SCHED=W:K:N2`: stage switch at K or when the IP stops itself, restart on the run's model from the plan-best iterate.
6. `STOP_FIRST`, `STOP_FIRST_MULTI` are census tools; they stay in the dump driver only.

Checks: (U-R1) all new flags off: cube seed 0 and capsule seed 3 rows identical to the stored ones on the same node;
(U-R2) bench and dump drivers give identical rows for S1 on cube seeds 6 and 15 and for S2 on seed 6; (U-R3) later
excursions unchanged: `streams[1:]` of a `--from-us` run identical with and without the flags (as U-A5).

### 4.4 Fallbacks

**FR-1 E-R1 below 10/20.** Read the cross-tab first. If discovery fell (fewer than 10 straddles handed off): the 12/12
of seeds 0-19 was luck on the discovery side; go to workstream X with S1 as the base, which has 40 seeds behind it. If
conversion fell: run E-R2's hand-off on the same seeds.

**FR-2 Gate G1 fails or slows a push task by more than 10%.** The threshold lengthens first explorations whose first
response is weak. In order: (a) apply `--ip-guard-tau 0.3` only when a blur is configured (`ROUND_G` or `BLUR_SCHED`
set), i.e. make it part of the box recipe and leave every other task at 0.05; (b) keep 0.05 as the response but give the
first exploration its own stall patience after the first response (`--ip-stall-first 120`, new flag; the pinch response
comes at 85-170 and straddles at 110-380, so 120 is the smallest value worth testing); census on the cube before the
gate.

**FR-3 Gate G2 fails on a task where the iterate hand-off binds** (PushBox2d 3/6, knob 1/20 under A\*). Keep `auto` as the
default and use `autosim` only in the box recipe; record which hand-off each gate run took.

**FR-4 U-R2 differs.** The two drivers have diverged somewhere else; diff them (`results/dump_instrumentation.patch` lists
the intended differences) before any gate run.

## 5. Workstream X: patient re-exploration

### 5.1 What is wrong today

After round 0 the solver runs fidelity cycles and LPEC rounds. On the cube they are structurally unable to find a straddle
(section 1 item 7): too short, Gauss-Newton, and in S2 on true normals. A missed run spends a median 2100 iterations there.
Meanwhile a second exploration with the first-exploration rules has, per section 1 items 4 and 5, a straddle for six of
NSU1's eight misses.

### 5.2 Change

New flag `--reexplore N` (default 0 = today's solver). After round 0's LFDDP, if the run has NOT responded meaningfully
(`r_inc > (1 - ip_guard_tau) * r0`), the next N "cycles" are re-explorations: the same call as the first exploration
(`guard_first`, `BLUR_SCHED` stages, `--ip-cap-first`, the first-exploration hand-off), followed by LFDDP as in round 0.
The incumbent is kept throughout; a re-exploration can only improve it. Once the run has responded meaningfully, or after
N re-explorations, the ordinary cycles and LPEC rounds take over unchanged.

Two things have to be chosen, and they are the experiments:

| Id | Start of the re-exploration | Curvature weight | Rationale |
|---|---|---|---|
| X-a | all-zero controls (as round 0) | the OTHER weight: `--ip-hess 0.5` if round 0 used 1, and back | the two weights end with straddles on 13 + 13 seeds, union 17 |
| X-b | all-zero controls | the same weight | control for X-a: how much of the union is a second draw of the same procedure |
| X-c | smoothed simulation of the first exploration's plan-best controls | the same weight | continue the drift (slow seeds: straddles at 310-380) and give a stopped IP a clean, consistent start |

X-a and X-b restart the same deterministic solver with a different or identical numerical setting; they do not enumerate
contact sequences, but they are a second attempt. **(decision)**: section 14.6 item 4 flagged the same idea as borderline.
X-c is a continuation and needs no decision.

Budget: the re-exploration's IP iterations are not counted in `--total-budget` (as A-4); its LFDDP iterations are.

### 5.3 Checks before spending solves

| Id | Check | Pass |
|---|---|---|
| P-X1 | Replay from stored data, no new code: for each of S2's misses on seeds 0-39, does the GH1-style census (first exploration, `--ip-hess 0.5`, cap 400) end in a straddle? Run GH1 on seeds 20-39 (15 minutes). | straddle for >= half of S2's misses |
| P-X2 | Same for a second run of the SAME setting (GW1 flags, a second process): how many of S2's misses end in a straddle | gives the X-b baseline; X-a is worth its extra compile only if P-X1 > P-X2 by >= 3 seeds of 40 |
| U-X1 | `--reexplore 0`: rows identical to the code before | identical |
| U-X2 | `--reexplore 1` on a seed that solves in round 0 (6): no re-exploration happens, row identical | identical |
| U-X3 | `--reexplore 1` on seed 5: `streams` shows a second exploration with `guard_first`, the first-exploration cap and the stage switch; the incumbent never gets worse | as stated |

### 5.4 Experiments (all with recipe S2 unless noted; seeds 0-19 then 20-39)

| Label | Flags added | Reference |
|---|---|---|
| XA1 | `--reexplore 1`, X-a | NSU1 12/20 |
| XB1 | `--reexplore 1`, X-b | NSU1; separates "other weight" from "second draw" |
| XC1 | `--reexplore 1`, X-c | NSU1 |
| XA2 | `--reexplore 2`, X-a (weights 1, 0.5, 1) | XA1; is a third attempt still productive |
| XS1 | the best of the above on recipe S1 | NSS1 17/40 |

Read-outs: straddle handed off in round 0 / in a re-exploration; solved in round 0 / after a re-exploration; iterations and
time of misses (T2). Target T1.

### 5.5 Fallbacks

**FX-1 P-X1 and P-X2 both find a straddle for fewer than a third of the misses.** The misses are then a stable class, not
slow or unlucky runs. Skip 5.4 and go to workstream D with the list of those seeds; still implement `--reexplore` in its
cheapest form (X-c) only if D-1 shows that a clean restart recovers stopped IPs.

**FX-2 Re-explorations find straddles but they do not convert** (cross-tab: straddle handed off in the re-exploration,
not solved). The re-exploration's hand-off competes with a round-0 incumbent that already has a small response. Use the
re-exploration's own hand-off rule (plan-best, ignoring the incumbent) and start its LFDDP at sigma 1 with a fresh model
ladder, exactly as round 0 does; check with U-X3 that this is what happens.

**FX-3 The re-exploration reproduces round 0** (same iterate, same end). Expected for X-b if the run is deterministic on
one node; then X-b is not a second draw and the complementarity of item 4 is all due to the weight. Keep X-a.

**FX-4 Solves go up but T2 fails** (misses still cost > 1200 iterations). Add an early exit for the non-responding case:
when N re-explorations have ended without a meaningful response, skip the Gauss-Newton cycles and stop (they converted 1
of 8 such runs in NSU1). Report solves with and without the exit; it must not change solved runs.

**FX-5 The capsule or the gate loses solves with `--reexplore 1`.** On responding runs the flag does nothing by
construction; check which runs entered a re-exploration and why (`streams`). If old tasks enter it because their response
is below 30% after round 0, tie the trigger to the first exploration having ended at its cap without a response.

## 6. Workstream D: the discovery ceiling

Three seeds (1, 4, 14) have no straddle under either curvature weight, and half of all explorations end because the IP
stops itself. These are diagnostics first; a method follows only from what they show.

**D-1 Anatomy of IP self-termination** (no solves; `results/rg` dumps with `IP_TRACE=1`, columns in `scripts/an_trace.py`).
For every exploration that ended with status 5 or 6, the last 40 trace rows: inertia correction, step size, line-search
backtracks, primal and dual infeasibility, and the geometry class at the last healthy iterate (`an_geo.py --prof`).
Classes to count: (S-a) after a straddle, forces rising (the blurred model has no consistent squeeze: expected, and S2
already leaves the blurred model there); (S-b) before any straddle, a pad penetrating or the cube tipping; (S-c) at the
start (iterations < 60).

| Outcome | Next step |
|---|---|
| S-a dominates | nothing to fix in stage 1; the stage switch is the remedy. Move the fixed switch iteration earlier only if straddles are being lost before 320 (count them) |
| S-b dominates | restart stage 1 from the plan-best iterate with a fresh filter (X-c covers this); if the restart stops again within 40 iterations, raise the first inertia correction of the restart (`delta_w0`) by 100 and test on those seeds |
| S-c is frequent | an initial-phase problem: check `--ip-hess 0.5` vs 1 on those seeds; half curvature should not be used in the first 60 iterations |

**D-2 Jaw collapse** (seeds 4, 5, 10, 14 and the Yaw22 census). Two arms on those four seeds plus the Yaw22 task, census
only: (i) `GripperCubeLiftRJ10` and `RJ100` with recipe S2 at cap 400 (RJ100 at cap 240 removed every collapse but gained
nothing; cap and stage 2 were missing); (ii) the coupled-jaw gripper (`COUPLED = True`, needs `FULLLAW=1`), which is what
a Robotiq does and cannot collapse onto one side. (ii) changes the task, not the method; it answers whether the collapse
class is an artefact of two independently driven jaws. Read-out: collapses, straddles, IP failures.

**D-3 Exploration speed that survives.** Curvature weight 0.3 / 0.5 / 0.7 in the first exploration, census with recipe S2's
stage 1 (cap 400), 20 seeds each. Read-outs: iterations to the first straddle, straddles at the end, IP failures. Only
half curvature has been measured (same straddles in 60% of the iterations, one more IP failure).

### Fallbacks

**FD-1 D-1 cannot classify** (failures spread over all three classes). Treat self-termination as a stopping time, not a
defect: hand-off or stage switch from the plan-best iterate is already in place; put the effort into workstream X.

**FD-2 Stiff or coupled jaws remove the collapse and nothing else improves.** Then collapse is one way of failing among
equals and seeds 4 / 14 fail for another reason; record their final classes and stop. Do not adopt a jaw weight.

**FD-3 Every curvature weight below 1 raises IP failures above 12/20.** Keep 1 for round 0 and use the lower weight only
in re-explorations (X-a), where a failure costs one attempt.

## 7. Workstream C: carry and stack

The push is the planning model's own optimum, so nothing in workstreams R, X, D can fix it. The one arm that ever left
the push basin was the z-heavy cost of section 14.5, and it was never given the true weights back.

**C-0 Zero-code test (diagnostic).** Phase 2 from the stored z-heavy plans: the solver with recipe S1's flags (no ROUND
variables for the capsule), task `GripperCapsuleCarry` (true weights), `--from-us results/dg/plans/CCZ10_GripperCapsuleCarryZ10_{seed}.npz`,
`--lpec 2`. Seeds: those whose Z10 plan lifted (7 of 9). Also from the CCZ30 plans. Read-outs: solved; whether the grasp
survives the first excursion (capsule height along the incumbent); final xy error.

| Outcome | Next step |
|---|---|
| >= 4 of 7 solve | the two-stage COST works: C-1 |
| grasp kept, xy still short | the carry itself is the problem, not discovery: lengthen the horizon / check the wrist force limit along the witness; rerun |
| grasp dropped at the first excursion | the excursion falls back into the push basin: C-0b = same start with `--lpec-start fine --sig0 0.1` (no coarse excursion from the grasp) |

**C-1 Two-stage cost in one process (decision).** In the first exploration only, the scored free-joint z rows of Q and Qf
are multiplied by k (10); from the hand-off on, the true weights. The stage and terminal weights are runtime parameters
of the transcription (`Pof(boosts, sig)` already scales the terminal weight), so this is a second parameter set for the
first exploration, not a recompile. It changes what discovery optimises, hence the decision; it prescribes no contact.
Arms: capsule carry, cube carry (recipe S2), capsule stack; 10 seeds each.

**C-2 Slippery support, retried properly (decision, only if C-0 fails).** `ICE_MU` broke the IP at 0.05 on the plain lift.
A push cannot stop at the goal on a slippery table, a grasp can; that argument is untested for carry. Census on capsule
carry with `ICE_MU` 0.3 and 0.15 (`ICE_SPLIT=1`), `--ip-guard-tau 0.9`: does the iterate still turn into a push, and how
many IP failures.

### Fallbacks

**FC-1 C-0 cannot run** (plans incompatible with `--from-us`). `scripts/prep_phase2.py` converts stored plans; the Z10 task
variant shares model and controls with the base task, so only the file naming differs.

**FC-2 C-1 lifts but does not carry on the cube.** Combine with workstream X: the re-exploration keeps the z-heavy weights
while the run has not responded; report cube and capsule separately.

**FC-3 Neither C-1 nor C-2 gives a solve.** Carry and stack then need a change outside the user's current constraints
(a second goal stage). Stop and report; do not build it.

## 8. Workstream A: Allegro bar lift

### 8.1 Hypothesis

The thumb does not close because closing it costs more control effort than the barrier can pay. Discovery is driven by
barrier terms of size mu = 1e-3 per contact and stage; the task's effort weight on a finger joint is 0.01 per rad^2, so a
1.4 rad closure costs about 0.01 per stage, three times the 0.003 per stage the barrier gains from bringing that contact
from 35 mm to 2 mm. The balance point, R u = mu / gap x lever, is u = 0.17 rad at a 35 mm gap and a 6 cm lever; the measured
thumb commands are 0.07-0.15 rad on four of six seeds (section 1 item 11). The wrist does the work because 10 cm of wrist
travel costs 5e-5 per stage in the same currency.

A dimensionless number makes this checkable for any actuator: the **acquisition ratio**
`a_i = mu / (R_i range_i^2)`, the barrier's unit against the effort of a full-range command.

| Actuator | R | range | a |
|---|---|---|---|
| gripper jaw | 0.1 | 0.0425 m | 5.5 |
| gripper / Allegro wrist translation | 0.01 | 0.3-0.4 m | 0.6-1.1 |
| gripper wrist rotation | 0.001 | 3.2 rad | 0.1 |
| Allegro finger joint | 0.01 | 1.5 rad | 0.04 |

The jaws (a = 5.5) close freely, even too freely (collapse); the finger joints (a = 0.04) do not move; wrist yaw
(a = 0.1) is never used on any task. All three match section 15.

### 8.2 Change

In the first exploration (and in re-explorations of workstream X), the effort weight of actuator i is scaled by
`rho_i = min(1, mu / (a_min R_i range_i^2))` with `a_min = 3`: every actuator gets an acquisition ratio of at least 3; the
true R returns at the hand-off. `range_i` is the control range of the model, `mu` the exploration's barrier parameter, so
nothing is task-specific. This is a homotopy on the effort weights; it does not touch the task cost on the object and
prescribes no contact.

### 8.3 Checks and experiments (H200; the Allegro runs take 3-14 minutes each)

| Id | Run | Pass / read-out |
|---|---|---|
| P-A1 | Prediction from stored dumps, no solves: thumb command at the end of each ABa / ABs exploration against the balance point computed from that run's thumb gap (`scripts/an_joints.py` plus the gap from `mechlib.kin`) | commands within a factor 2 of the balance point on >= 7 of 10 seeds; otherwise the hypothesis is weak, see FA-1 |
| E-A1 | Task variants `AllegroBarLiftRF01` and `RF001` (finger-joint R x 0.1 / x 0.01 for the whole solve; own `__init__` under `register`, check `t.R` and `t.u_offset`), first exploration only (`STOP_FIRST=1`, cap 240), seeds 0-9 | thumb travel grows with 1 / R; thumb within 6 mm of the bar in >= 6/10 at x 0.01 (T6) |
| E-A2 | The same variants, full solver with `--ip-guard-tau 0.3 --handoff-from autosim` | first solves; hand-off class (thumb opposed to the fingers or not) |
| E-A3 | Exploration-only scaling (8.2) as a runtime parameter set, true R afterwards | E-A2's solves kept with the true effort weights in the final plan |
| E-A4 | Wrist rotation on the cube: `rho` from 8.2 applies to it too (a = 0.1); census with recipe S2 | wrist yaw moves (today < 1 deg); straddles and IP failures against GW1 |
| E-A5 | Gate with exploration-only scaling: AllegroPen, AllegroCube, AllegroBall first, then the full gate | T4; watch for fingers leaving a grasp they start in |

### Fallbacks

**FA-1 P-A1 fails or E-A1 shows no extra thumb travel.** Effort is then not what holds the thumb. Return to the drift-rate
reading (the thumb's pull is a tenth of a near finger's): census with `--ip-hess 0.5` and cap 480, and the planning far-field
margin for the thumb pair only (section 14.6 item 6). One H200 hour decides between them.

**FA-2 The thumb closes but lands on the fingers' side or on top** (one-sided, as the cube's collapse). The bar is a
capsule, so the slide exists; give the exploration its patience (`--ip-guard-tau 0.3` is already in E-A2) and read the
census before anything else. If the hand pins the bar against the table with large forces (fingers 8-140 N in section 14),
note it and test E-A3's scaling on the wrist's vertical axis alone.

**FA-3 Lower effort weights make plans erratic or break the IP** (fingers flailing, restoration failures above the
baseline's). Raise `a_min` stepwise from 0.3 (weaker scaling) and take the smallest value that reaches T6.

**FA-4 Solves appear only with the lowered R kept to the end** (E-A2 yes, E-A3 no). The conversion needs the freedom too:
keep the scaling through LFDDP at the coarse levels and restore R with the model ladder (tie `rho` to the smoothing level,
1 at the finest level), then repeat E-A3.

**FA-5 E-A5 fails on an in-hand task.** Restrict the scaling to actuators whose joint has no robot-object contact within
the far-field margin at the start state (they have nothing to hold), or to runs whose first exploration ends without a
response. Report the gate for each restriction.

## 9. If the cube stays below target after R, X and D

In this order:

1. **Closure confined to the first exploration** (section 9.3 item 1 of `HANDOFF_curvature_and_patience.md`), now under
   recipe S2 and with re-explorations. Closure and split reached 7/20 before the stall was removed; it has never been run
   with the present first-exploration rules. It is a cost term; it stays out of every later phase.
2. **Stage 2 tried from two or three iterations of stage 1** with the best true-law outcome kept. Selection rules on p and
   r cannot find the straddle (item 3 of section 1); a 100-iteration true-normal stage can, because it lifts or does not.
   This is a small multi-start over one exploration's own iterates. **(decision)**
3. **A contact-mode step at stalls.** Excluded so far; stop and discuss.

## 10. Decisions needed from the user

| # | Item | Why it needs a decision | Default if no answer |
|---|---|---|---|
| 1 | X-a / X-b: restart the exploration from zero controls with another curvature weight | a second attempt of a deterministic solver; borderline with "no multiple attempts" | run the checks P-X1, P-X2 and X-c only |
| 2 | C-1: z-heavy weights in the first exploration | changes the cost that discovery optimises | run C-0 (diagnostic) only |
| 3 | C-2: slippery support in the exploration model | planning-model change with a clear risk for push tasks | not run |
| 4 | 9.2: stage 2 from several stage-1 iterates | multi-start | not run |
| 5 | D-2 (ii): coupled jaws | changes the task's embodiment | census only, reported as a diagnostic |

Workstream A's effort scaling is proposed as a method change without a decision flag: it alters only the control-effort
weights during discovery, by a rule computed from the model. Say so if that reading is wrong.

## 11. Order, compute, schedule

| Stage | Work | Compute | Wall |
|---|---|---|---|
| 0 | P-X1, P-X2 (two censuses on seeds 20-39 plus stored data); D-1 (offline); P-A1 (offline); C-0 (14 short full runs) | 1 CPU allocation of 16 cores | 1.5 h |
| 1 | E-R1, E-R2, E-R3 (three full arms of 20 seeds) | 3 allocations | 1.5 h |
| 2 | Code `--reexplore` (5.2) with U-X1..3; E-A1 census on one H200 | interactive + 1 H200 | 2-3 h |
| 3 | XA1, XB1, XC1 on seeds 0-19; D-2, D-3 censuses; E-A2 | 4 allocations + 1 H200 | 2 h |
| 4 | Best X arm on seeds 20-39; XA2; XS1; E-A3; C-1 if decided | 4 allocations + 1 H200 | 2-3 h |
| 5 | Port (4.3), U-R1..3, gate G1 / G2, then the gate with `--reexplore 1` and with effort scaling | 2 H200 + CPU | 3 h |
| 6 | Results log (section 14 of this file), GIFs of the best and worst plans | - | 1 h |

Costs measured on 2026-11-26 (ice-bw-cpu, 16 cores, 6-10 processes per allocation): a 20-seed census 10-15 minutes; a
solved cube run about 7 minutes, a missed one 20-35; a 20-seed full arm 1-1.5 hours with four processes of five seeds.

Operational notes:

- Census: `JAX_PLATFORMS=cpu LFV=dump DUMP_KINDS=ip IP_TRACE=1 STOP_FIRST=1 STOP_FIRST_MULTI=1 DUMP=<dir>/<label>_{seed}.pkl
  RESDIR=<dir> <Task> <a:b> <label> cen.jsonl <flags>`, one line per five seeds, through `scripts/remote_q.sh <jobid> <file> <P>`
  (or `scripts/local_q.sh` on the current node). Full runs: the same without the two STOP variables and with
  `DUMP_KINDS=ip,pb`, so that the census can be read from the same run.
- Job files of every arm of section 15 are `results/rg/w*.txt`; copy and edit rather than retype.
- `ps` patterns for `pkill` inside `srun --overlap` match all of the user's jobs on that node; other sessions share nodes.
- The interactive node holds four solver processes (32 GB); allocations of 16 cores hold eight.
- Patches (`ROUND_*`, `BLUR_SCHED`, `REG_*`, `ICE_MU`) force `IPPAS_EXPORT=''` through `scripts/plfv_dump.py`.
- Back up every edited script to `results/<name>_pre_<what>.bak` first, as before.

Stop points (discuss before going on): E-R1 fails after FR-1; the gate fails after FR-2 / FR-3; P-X1 and P-X2 both fail
(FX-1) and D-1 does not classify; section 9.

## 12. Hypotheses

| # | Hypothesis | Tested by | Falsified if |
|---|---|---|---|
| R1 | The two-stage recipe's 12/20 holds on new seeds | E-R1 | < 10/20 on seeds 20-39 |
| R2 | With stage 2 present, a simulated hand-off adds nothing | E-R2 | conversion or solves differ by >= 3 from NSU1 |
| R3 | A 30% response threshold is neutral on the old examples | E-R5 | T4 fails for G1 |
| X1 | Most of the recipe's misses are slow or unlucky explorations, not a stable class | P-X1, P-X2 | a second census finds a straddle for < 1/3 of the misses |
| X2 | A patient re-exploration converts them | XA1 / XB1 / XC1 | no arm gains >= 4 of 20 over NSU1 on matched seeds |
| X3 | The other curvature weight is worth more than a second draw of the same | XA1 vs XB1, P-X1 vs P-X2 | XA1 <= XB1 + 1 |
| X4 | Gauss-Newton cycles and LPEC rounds do nothing for runs that have not responded | FX-4's early exit | the exit loses solves |
| D1 | IP self-termination mostly happens after the straddle, in a model that cannot squeeze | D-1 | class S-b or S-c is the largest |
| D2 | Jaw collapse is a property of independently driven jaws | D-2 | coupled jaws collapse or stall as often |
| C1 | A grasp found with z-heavy weights survives the return of the true weights | C-0 | < 2 of 7 solve and the grasp is dropped |
| A1 | The Allegro thumb is held by the effort weight, not by a slow drift | P-A1, E-A1 | thumb travel does not grow with 1 / R |
| A2 | The acquisition ratio predicts which actuators discovery can use | E-A1, E-A4 | wrist yaw still unused at a >= 3, or finger joints move at a = 0.04 |
| A3 | Effort scaling confined to discovery is enough | E-A3 vs E-A2 | solves only with the lowered R kept to the end |
| O1 | No adopted setting hurts the old examples | gates of stage 5 | T4 fails |

My confidence: R1 uncertain (12/12 on the discovery side of 20 seeds, and the same recipe's stage 1 gave different seeds in
another arm); R3 uncertain, untested; X1 likely (six of eight misses have a straddle in another stored exploration); X2
probable given 85-100% conversion; X3 open; X4 likely; D1 probable; D2 open; C1 open; A1 probable (the balance point matches
four of six seeds, the two others moved further and I have not separated why); A2 open beyond the three data points; A3 open.

## 13. Risks

- **Small numbers.** Every solve-rate comparison so far has p > 0.2. The plan's targets are set on 40 seeds for that reason,
  and the census counts are the instrument for choosing between arms.
- **Run-to-run variation is large.** The same stage-1 settings gave straddles on different seeds in two arms. A gain from a
  re-exploration may be a second draw rather than a better method; XB1 exists to measure that, and the answer changes how
  the result should be described, not whether it is useful.
- **The recipe is a box recipe.** The blur applies to sphere-box pairs; the capsule and the Allegro bar do not use it. A
  default for all tasks needs the gate, and the threshold may have to stay with the recipe (FR-2).
- **Effort scaling may release grasps.** Lower effort weights let fingers move freely during discovery; on in-hand tasks
  that start in a grasp this could cost stability (E-A5, FA-5).
- **The acquisition ratio is a three-point pattern.** It fits jaws, finger joints and wrist yaw; it has predicted nothing
  yet.
- **Three compiles per process** for the two-stage recipe; with re-explorations at another curvature weight no further
  compile is needed (the weight is a runtime parameter), but check it in U-X3.
- **Carry may be outside the present constraints.** C-0 costs an hour and tells.

## 14. Results log

See `HANDOFF_staged_exploration_results.md`. Briefly: E-R1 8/20 (R1 falsified; S2 20/40 CPU, 14/20 GPU on 0-19); X2, X3, X4, C1, A1 falsified; D1 holds;
effort-amax and D-3 within noise; gate G2 (`--ip-guard-tau 0.3 --handoff-from autosim`, LFV=next) 114/114 at 0.91x total time.
