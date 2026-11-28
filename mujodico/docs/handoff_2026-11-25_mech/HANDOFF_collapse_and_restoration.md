# Cube lift: why half the seeds failed, and what moved it to about 80% (2026-11-27, night)

Status: **done for this session; nothing adopted.** This follows `HANDOFF_staged_exploration_results.md` (same folder, "the
previous results"). All paths are relative to this folder (`mujodico/docs/handoff_2026-11-25_mech/`) unless they start with
`../`. Task conventions are unchanged: `GripperCubeLift`, real start, 50 steps of 0.05 s, all-zero controls, success = true-law
metric < 0.01. Everything ran on CPU nodes; no GPU was used. No old-example gate was run.

Every run has finished and every allocation of this session is released. `python3 scripts/cx/rows.py` prints all counts.

## 0. Summary

1. **The outcome was decided by the start geometry, not by noise.** One number predicts it: the direction from the cube to the
   wrist start, measured in the cube's frame (phi; 225 deg = straight at a vertical edge). With recipe S2 (20/40):
   - sector A, phi < 214 deg (the gripper comes at a face): 1 of 13 seeds solved;
   - sector B, 214-241 deg (a vertical edge passes between the pads): 18 of 24;
   - sector C, > 241 deg: 1 of 3.
   Figure: `results/cx/fig_sector.png`.
2. **S2 solved exactly the seeds whose first stage reached a feasible straddle:** 17 of 18 with one, 3 of 22 without. So S2's
   problem was discovery, and its 20 misses split into two mechanisms:
   - **jaw collapse** (15 of 20): both jaws close during the approach, before the cube is between them;
   - **the IP's restoration phase** (24 of 40 first stages enter it, 23 of those never return a feasible iterate).
3. **The straddle counts in the previous results included infeasible iterates.** Counting feasible iterates only, "15 of 20
   ever" becomes 13 and "16 of 20" becomes 12-15. The correction is 1-4 seeds per census; the classes at the end change more.
4. **Two changes fix discovery.** Counting feasible straddles in the first exploration, 40 seeds, baseline 24:
   - jaws held open during discovery (effort weight of the two jaw commands x 55): 34, and sector A goes from 3/13 to 12/13;
   - cube rotational inertia x 10 in the planning model: 35, and restoration entries fall from 28 to 6;
   - jaw-hold + a lighter planning cube (mass x 0.3, inertia unchanged): **40 of 40**.
5. **Full solver, seeds 0-39: 20/40 -> 31-33/40.** On unseen seeds 40-79 the best arm solves 33/40 and the S2 baseline 11/40.
   Solved runs take about 200 iterations (S2: about 400).
6. **What is left is conversion, not discovery.** In the best arms 37-40 of 40 first explorations contain a feasible straddle,
   and every miss is a run whose true-law metric never moved. Section 6 has the mechanism and the next tests.
7. **Capsule lift is not hurt:** 40/40 with an effort cap on all actuators, 38/40 with the cap on the jaws only (before: 37/40).

## 1. Patterns in the previous results

Read from the stored rows and dumps (`results/rg`, `results/se`); no new runs.

**Seeds are consistent across arms.** On seeds 20-39 the four arms that ran (NSS1, NSU1, XC1, XC1E) agree on 19 of 20 seeds:
7 solved by all, 12 by none. On seeds 0-19, over 11-12 arms, six seeds are solved by at least 10 arms and four by at most
one. Table: `python3 scripts/cx/an_matrix.py` (repo root).

**The approach direction explains it.** The wrist starts at the origin with the jaw axis along world y and never yaws (< 1
deg). The cube sits 100-165 mm away at an azimuth of 22-54 deg, with yaw +-29 deg. phi = 180 deg + azimuth - cube yaw.

| Sector | phi | Seeds | S2 (CPU) solved | Feasible straddle in the stage-1 census GW1 |
|---|---|---|---|---|
| A | < 213.7 deg | 13 | 1 | 3 |
| B | 213.7-241 deg | 24 | 18 | 19 |
| C | > 241 deg | 3 | 1 | 2 |

The fixed-yaw censuses of the earlier session fit: `Yaw22` puts 19 of 20 seeds in sector A and has 14 jaw collapses; `Yaw0`
spreads seeds over A and B and is in between.

**Why the sector matters** (figure `results/cx/fig_top_sector.png`; traces with `scripts/an_geo.py ... --prof`). The two
pads share one x coordinate, so the gripper meets the cube with a flat front, and the pad that leads in y arrives first.
- Sector B: the cube's nearest vertical edge lies between the pads. One pad lands on each of the two faces next to that
  edge. From there the known slide works: the jaws re-open, the wrist centres, opposition rises from 0 to 1 (seeds 2, 19).
- Sector A: both pads see the same face as their nearest feature. The trailing pad can only get closer to it by closing its
  jaw toward the leading pad. Both jaws end closed to 2-6 mm on one face (seeds 37, 24, 14).

## 2. Mechanisms

### 2.1 Jaw collapse (15 of S2's 20 misses; 11 of them in sector A)

- The jaws start closing in the first five IP iterations, while the pads are still 20-40 mm away (seed 37: 40 mm -> 27 and 20
  mm at iteration 5, 5 mm at iteration 110).
- Nothing in the task pays for this. The barrier on the lifted contact forces pulls every pad sphere toward its own nearest
  point, and a jaw is that pad's private degree of freedom. Closing a jaw fully costs 0.1 x 0.04^2 = 1.6e-4 per stage against
  a barrier unit of 1e-3: the effort term cannot hold the jaws open.
- In seed 37 the leading pad starts 8 mm *above* the cube's nearest edge, which is the sector-B configuration. Its jaw closes
  13 mm during the approach and carries it down onto the face. The collapse is what turns an A seed into a failure.
- In the blurred model the collapsed state is as good as a hover straddle (plan metric 0.55-0.58 against 0.56-0.58): a
  one-sided push tips the cube 3-6 mm. There is no gradient out of it.

### 2.2 The IP loses feasibility and its restoration phase cannot recover (24 of 40 S2 first stages)

- In 47 of 49 restoration entries checked, the largest constraint violation just before is the **dynamics row of the cube's
  angular velocity**; the contact-law rows are 10-100 times smaller (`scripts/cx/an_defect.py`).
- The cube's rotational inertia is 4.2e-5 kg m^2. With a 0.05 s step, 1 mN m of torque imbalance is 1.2 rad/s of defect in one
  step. Pad forces of 0.2 N with millimetre levers reach that. Traces show the defect spiking to about 1 every few iterations
  and recovering, until one spike does not.
- The line search then fails three times (13-17 backtracks, step about 0) and the IP enters restoration. Restoration keeps
  the dynamics rows hard (only path rows get elastic variables), takes steps of norm 100-8000 and ends in status 5. Of 24
  entries, 1 returned a feasible iterate.
- **Test of the cause:** cube rotational inertia x 10 in the planning model (`PLAN_INERTIA=10`, census CI10) cuts restoration
  entries from 28 to 6 of 40 and raises feasible straddles from 24 to 35.
- **A hypothesis of mine that failed:** I first blamed a spurious torque from the normal blur (the radial force is applied at
  the true contact point, so its line misses the cube centre by up to 4 mm). Removing that torque (`ROUND_MODE=ncorep`)
  leaves restoration entries at 32 of 40. The stiffness is the cause; the blur torque is not.

### 2.3 Earlier straddle counts included infeasible iterates

`scripts/an_geo.py` classifies the geometry of whatever iterate it is given. After a blow-up the lifted states are free
variables, and they often look like a straddle. Counting a straddle only when the IP is in its normal mode with primal
infeasibility below 0.05 (`scripts/cx/an_feas.py`):

| Census (seeds 0-19) | Previous count, ever | Feasible only | Jaws collapsed at the last feasible iterate |
|---|---|---|---|
| GW1 (baseline) | 15 | 13 | 4 |
| GW1b (baseline, second run) | 14 | 12 | 4 |
| GA11 (effort cap 1.1, jaws x 5) | 16 | 12 | 3 |
| GA03 (effort cap 0.3, jaws x 18.5) | 16 | 15 | 0 |

The previous results called the effort cap "within noise", and on 20 seeds at these weights it is (+3 at most). What the
old census does show is that the collapse class empties as the jaw weight rises. The clear effect needed a stronger cap
confined to the jaws and 40 seeds (section 4).

A stricter rule I used early in this session (count nothing after the point where 80% of the remaining iterations are
infeasible) gave lower numbers (8, 10, 12). The table above and everything below use the per-iterate rule.

## 3. Changes made (all off by default; every edited file backed up first)

| What | How to switch it on | Where |
|---|---|---|
| Jaw-hold in discovery | `--effort-amax 0.1 --effort-act 6,7` (existing flags; jaw effort x 55 in the first exploration only) | `scripts/lfddp_v_dump_rx.py`, `_rp.py` |
| The same for all actuators | `--effort-amax 0.1` (jaws x 55, wrist z x 11, wrist x/y x 2.8) | same |
| Planning-only cube inertia | `PLAN_INERTIA=10` (existing) with new `PLAN_STAGE=2` to confine it to the first-stage model | `../handoff_2026-11-24_pace/scripts/support_patch.py` |
| Lighter planning cube | `PLAN_MODEL=GripperCubeLiftM03 PLAN_STAGE=2` (mass x 0.3, inertia unchanged) | `scripts/mech_tasks.py` (`_mass`, also `M05`) |
| Stage 2 from a rollout | `STAGE2_SIM=1`: stage 2 starts from the stage-2 model's rollout of the source iterate's controls | `scripts/lfddp_v_dump_rp.py` |
| Rollout re-projection | `--ip-reproject N`: when the first exploration's IP is found in restoration (or stopped), restart it from the rollout of the last feasible read-out iterate's controls, at most N times | `scripts/lfddp_v_dump_rp.py` |
| Torque-consistent blur | `ROUND_MODE=ncorep` / `ncylp` | `../handoff_2026-11-24_pace/scripts/round_patch.py` |
| IP option overrides | `IP_OPTS=theta_max_fact=1.0` | `scripts/plfv_dump.py` |
| Early stage switch | `STAGE1_PTAU=0.2` | `scripts/lfddp_v_dump_rp.py` |

- `LFV=dumprp` selects `scripts/lfddp_v_dump_rp.py`, a copy of `lfddp_v_dump_rx.py` with the three new options. With them off
  it was not re-checked for row identity against `dumprx`; do that before porting anything.
- Backups: `results/plfv_dump_pre_ipopts.py.bak`, `results/round_patch_pre_pointmode.py.bak`,
  `results/mech_tasks_pre_mass.py.bak`, `results/support_patch_pre_stage.py.bak`.
- `ncorep` and `ncylp` were unit-checked: same gap as the true collider, zero lever about the cube centre / vertical axis.

## 4. First-exploration censuses (seeds 0-39, cap 400, `results/cx/census_table.txt`)

Common flags: `ROUND_SPLIT=1 ROUND_MODE=ncore ROUND_G=1`, `--ip-guard 1 --ip-guard-tau 0.3 --ip-cap-first 400`,
`STOP_FIRST=1`. "Straddle" = feasible iterate, both jaws within 6 mm, true-normal opposition >= 0.3.

| Label | Change | Feasible straddle, of 40 | Sector A, of 13 | Restoration entered | Plan lifts (p < 0.3) | True law lifts (r < 0.3) |
|---|---|---|---|---|---|---|
| GW1 | baseline | 24 | 3 | 28 | 1 | 1 |
| CJ01 | jaw-hold | **34** | **12** | 24 | 6 | 5 |
| CI10 | planning inertia x 10 | **35** | 8 | **6** | 23 | 14 |
| CM03 | planning cube mass x 0.3 | 32 | 10 | 30 | 13 | 2 |
| CP | `ncorep` | 23 | 4 | 32 | 3 | 3 |
| CPJ | `ncorep` + jaw-hold | 32 | 10 | 26 | 5 | 3 |
| CPM | `ncorep` + mass x 0.3 | 37 | 12 | 10 | 30 | 15 |
| CPJM | `ncorep` + jaw-hold + mass x 0.3 | **40** | **13** | 6 | 40 | 21 |
| CA01 | effort cap on all actuators (30 seeds finished) | 21 of 30 | 7 of 10 | 20 | 3 | 3 |
| CNC / CCP | horizontal-only blur (`ncyl` / `ncylp`) | 18 / 17 | 5 / 3 | 28 / 28 | 3 / 1 | 0 / 0 |
| CCPJ | `ncylp` + jaw-hold | 22 | 7 | 26 | 7 | 6 |
| CT1 / CT01 | IP filter envelope `theta_max_fact` 1.0 / 0.1 | 20 / 0 | 2 / 0 | 31 / 40 | 1 / 0 | 1 / 0 |

Readings:
- **Jaw-hold** removes every collapse (classes at the last feasible iterate: 0 collapsed, 0 same-face) and brings the first
  straddle forward from iteration 195 to 112. With the jaws open the wrist centres on the cube and several seeds come down
  from above (seed 5: wrist at 116 mm while centring, low straddle at iteration 60).
- **Planning inertia x 10** is the only single change that makes the true-mass plan lift inside the exploration (23 of 40).
- **The light cube** makes any opposed squeeze lift at once, so the plan metric falls to about 0 in every CPJM run.
- **CPJM against CPJ** shows that `ncorep` adds nothing by itself; the gain of the combination is jaw-hold + light cube.
- Baseline on 20 seeds against 40: 24/40 against 34, 35, 40 has p = 0.02, 0.01, 5e-6 (Fisher, two-sided). Sector A with
  jaw-hold, 12/13 against 3/13: p = 0.001.

## 5. Full solver (S2 flags plus the change; `results/cx/logs`, `python3 scripts/cx/rows.py`)

S2 = `ROUND_SPLIT=1 ROUND_MODE=ncore ROUND_G=0.001 BLUR_SCHED=1:320:100`, `--ip-guard 1 --ip-guard-tau 0.3 --ip-cap-first 330
--handoff-from autobest`. Jaw-hold = `--effort-amax 0.1 --effort-act 6,7`. Light = `PLAN_MODEL=GripperCubeLiftM03 PLAN_STAGE=2
STAGE2_SIM=1`. Job files: `results/cx/wF_<label>.txt`.

| Label | Change | Seeds 0-39 | Straddle in first exploration -> solved | Median iterations, solved / missed |
|---|---|---|---|---|
| NSU1 (previous) | S2 | 20/40 | 18 -> 17 (stage 1) | about 400 / 2300 |
| FJ | S2 + jaw-hold | 25/40 | 32 -> 24 | 400 / 2428 |
| FPJ | `ncorep` + jaw-hold | 25/40 | 32 -> 25 | 416 / 2313 |
| **FPJM** | `ncorep` + jaw-hold + light | **31/40** | 37 -> 31 | 207 / 2114 |
| **FPJMR** | FPJM + `--ip-reproject 8` | **33/40** | 40 -> 33 | 210 / 2278 |
| FPAM | FPJM with the all-actuator cap | 29/40 | 39 -> 29 | 220 / 2132 |
| **FJI2** | S2 + jaw-hold + `PLAN_INERTIA=10 PLAN_STAGE=2 STAGE2_SIM=1` | **30/40** | 39 -> 30 | 246 / 2424 |
| FJIa | S2 + jaw-hold + `PLAN_INERTIA=10` in every planning model | 24/40 | not computed | 251 / 1046 |
| FQ1 / FQ2 | FPJM + `STAGE1_PTAU=0.2`, stage 2 of 100 / 200 iterations | 22/40 / 20/36 | 36 -> 22 | 246 / 2179 |

Unseen seeds 40-79:

| Label | Solved |
|---|---|
| FPJM | **33/40** (39 first explorations with a straddle) |
| FS2 (S2 baseline) | 11/40 |

Capsule lift, seeds 0-39 (`--ip-cap-first 160 --handoff-from autosim --ip-guard-tau 0.3`): PA (all-actuator cap) **40/40**,
PJ (jaw-only cap) 38/40 (misses 1, 17). Before: 37/40 with A\*, 20/20 + 17/20 with the simulated hand-off.

Readings:
- 31/40 and 33/40 against 20/40 on the same seeds: p = 0.02 and 0.004; FJI2's 30/40 has p = 0.04. FJ's 25/40 is not a
  confirmed gain (p = 0.37).
- FPJM solves 64 of 80 over both seed sets against 31 of 80 for S2 (p = 2e-7). On the unseen seeds alone, 33/40 against
  11/40 has p = 1e-6. Seeds 40-79 were not looked at before the run.
- The planning inertia has to stay in the first stage: in every planning model (FJIa) it costs 6 solves.
- The re-projection is worth 2 seeds here (seeds 9 and 33) and gives 40 of 40 first explorations a straddle. One arm, so
  treat +2 as unconfirmed. In a 4-seed unit test on seeds that all blew up early in the baseline (28, 20, 13, 32) it kept
  all four feasible to the cap and two reached a straddle.
- FPJM-type arms and FJI2 miss different seeds (in common: 1 and 29 only).
- Leaving the light stage early (FQ1, FQ2) loses 9 solves. The 4 missing FQ2 rows were cut by the end of the allocation.

## 6. What is left: conversion

In FPJM, FPJMR, FJI2 and FPJM on the unseen seeds, 155 of 160 first explorations contain a feasible straddle. All 33 misses
have a best true-law metric of 0.58-0.70 over the first exploration: the true cube was never lifted.

**What the plans look like** (`FPJM` seed 8, iterate 255; `scripts/cx/an_truegap.py FPJM cx 8 255`):
- The plan solves its own model (plan metric 0.0002, cube 81 mm up) with a lift that happens in the **last four of 50
  stages**. Before that the gripper comes down, hovers at the cube, goes back up to 124 mm and comes down again.
- At the lift the planned pad gaps are 0.2-1.4 mm: the light cube is lifted by force at a distance, without contact.
- In a MuJoCo rollout of the same controls one pad is 1.3 mm short and the other 2.4 mm into the face at that moment, and
  the cube is knocked 126 mm sideways and tumbles. The solver's own true-law read-out of this iterate is 1.8 (doing nothing
  is 0.64).
- Solved seeds have the same last-moment lift (seeds 5 and 10: first stage with the cube above 10 mm is 47). The true law
  happens to follow there. So the best arm's 75-80% is the rate at which a hover-and-yank plan survives the true law.
- With the true mass and jaw-hold only (FJ), the unconverted straddles are the old class: late (iteration 245), high (wrist
  at 72-80 mm), plan metric stuck at 0.57, and LFDDP "converges" at once from the gapped hand-off.
- FJI2's ten misses were not examined.

**Proposals, not run** (cheapest first):

| # | Test | Why |
|---|---|---|
| 1 | Closed-loop read-outs in the first exploration (`--ip-readout lqr --ip-ro-scope all`, existing flags) on FPJMR | the open-loop replay of a 1 mm hover fails on one pad arriving first; the tracked read-out is what the cycles already use |
| 2 | FPJMR with planning inertia x 10 as well, and FJI2 with `--ip-reproject 8` | the two best routes miss different seeds for different reasons; the light cube is what creates the hover lift, the inertia change is not |
| 3 | Mass x 0.5 (`GripperCubeLiftM05`, already registered) | less hover lift (0.49 N needs contact at about 1.5 mm) against a weaker pull to the straddle |
| 4 | Examine FJI2's misses with the stage-by-stage plan / true comparison | they are true-mass plans with a plan metric of 0.5, a different failure from the yank |
| 5 | Port jaw-hold to the bench driver and run the old-example gate | required before anything is adopted; jaw-hold is the only change that touches other tasks |

## 7. Falsified this session (do not re-run)

- A tighter IP filter envelope: `theta_max_fact` 1.0 gives 20/40 straddles, 0.1 gives 0/40 (the line search fails sooner and
  restoration starts at iteration 16-20).
- Horizontal-only normal blur with true or consistent contact points (`ncyl`, `ncylp`): 18 and 17 of 40, with 20-21
  restoration entries before iteration 100.
- The spurious-torque explanation of the blow-ups (`ncorep` alone: 23/40, restoration 32).
- Leaving the light-cube stage on a 20% plan response (FQ1 22/40, FQ2 20/36).
- The all-actuator effort cap is not better than the jaw-only cap on the cube (census 21/30; full 29/40 against 31/40). It
  is the better one on the capsule (40/40 against 38/40).

## 8. Files

| Path | Content |
|---|---|
| `results/cx/` | everything from this session: job files `w*.txt`, logs, dumps `<label>_<seed>.pkl` (4.7 GB), `census_table.txt`, figures |
| `scripts/cx/an_feas.py <label> <dir> <a:b> [Task]` | per seed: feasible straddle, last feasible class, blow-up, by sector (repo root, `.venv`) |
| `scripts/cx/an_arms.py label:dir[,dir]:a:b ...` | one line per census arm (section 4's table) |
| `scripts/cx/an_full.py label[:a:b] ...` | full arms: solved against straddle in the first exploration, list of misses |
| `scripts/cx/an_defect.py dir:label:a:b ...` | which dynamics rows are violated before each restoration entry (builds the planning model, 2-3 minutes) |
| `scripts/cx/an_start.py`, `an_matrix.py`, `fig_sector.py`, `fig_top.py` | start geometry and phi per seed; solve matrix over stored arms; the two figures |
| `scripts/cx/rows.py [label ...]` | solve counts of every arm in `results/cx` (run from this folder) |

| `scripts/cx/an_prof.py <label> <dir> <seed> [every]` | per read-out iterate of the first exploration: plan and true metric, feasibility, class, planned lift |
| `scripts/cx/an_truegap.py <label> <dir> <seed> <it>` | one iterate, stage by stage: the plan against the MuJoCo rollout of its controls (section 6) |

Operations:
- Cancelling a dispatcher job (`scancel` of the 1-core batch job) does **not** stop the solver processes it started on the
  allocation; kill the `xargs` and the processes by PID through `srun --jobid=<alloc> --overlap`.
- A census of 40 seeds takes about 40 minutes on 24 cores (8 processes of 5 seeds); a full arm 1.5-2 hours.
- Scratch was at 268 of 300 GB before this session; `results/cx` adds 4.7 GB.

## 9. Decisions for the user

| # | Item | My recommendation |
|---|---|---|
| 1 | Jaw-hold in discovery. The previous results left this to you as "close to a hand-tuned weight". It is now stated as a rule (no actuator's full-range motion may cost less than 10 barrier units during discovery) and it is what fixes sector A | adopt for the box recipe after the gate; use the all-actuator form if you want no actuator named |
| 2 | Planning-only changes to the cube (mass x 0.3 or rotational inertia x 10 in the first-stage model) | keep as the working recipe; they are model homotopies in the first stage only, and the true law judges every plan |
| 3 | Which of proposals 1-4 in section 6 to run next | 1 and 2 first: both are existing flags and one CPU allocation each |
| 4 | The gate (needs one or two H200s for about two hours) | run it on S2 + jaw-hold before anything else is ported |
