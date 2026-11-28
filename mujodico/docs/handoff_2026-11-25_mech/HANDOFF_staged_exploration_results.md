# Staged exploration: results (2026-11-26 night)

Status: **done.** These are the results of the plan in `HANDOFF_staged_exploration.md` (same folder; it is called "the plan"
below). Section numbers like "plan 5.2" point into it. Every allocation has been released, and nothing is running.

All paths are relative to this folder (`mujodico/docs/handoff_2026-11-25_mech/`) unless they start with `../`. The conventions
are the plan's: `GripperCubeLift`, real start, 50 steps of 0.05 s, all-zero controls, success = true-law metric < 0.01.
"Straddle" = both jaws within 6 mm of the cube with true-normal opposition >= 0.3.

Recipes as in plan 4.1:

| Recipe | Environment variables | Flags |
|---|---|---|
| S1 | `ROUND_SPLIT=1 ROUND_MODE=ncore ROUND_G=1 ROUND_GJ=0` | `--ip-guard 1 --ip-guard-tau 0.3 --ip-cap-first 240 --handoff-from autosim` |
| S2 (two-stage) | S1's, but `ROUND_G=0.001 BLUR_SCHED=1:320:100` | `--ip-guard 1 --ip-guard-tau 0.3 --ip-cap-first 330 --handoff-from autobest` |

## 0. Summary

1. **The cube-lift target (T1, >= 26/40) was not reached, and no change from this plan is adopted for the cube.**
   - S2 solves 12/20 on seeds 0-19 but only 8/20 on seeds 20-39 (E-R1 fails its bar of 10).
   - The best 40-seed count is 20/40. Two arms reach it: S2 on CPU, and S2 with re-exploration.
   - The best 20-seed count is 14/20, S2 on GPU (seeds 0-19).
   - Over all staged arms, 25 of the 40 seeds have been solved at least once. Fifteen never have: 1, 4, 5, 20, 22, 23, 24, 28,
     29, 31, 32, 34, 37, 38, 39.
2. **The four solver ideas were all falsified:**
   - patient re-exploration (X);
   - a second curvature weight (X3, D-3);
   - general effort scaling during discovery (`--effort-amax`);
   - the Allegro effort hypothesis (A1).
3. **The one adoptable result is gate G2:** `--ip-guard-tau 0.3 --handoff-from autosim` on the ported bench driver
   (`LFV=next`).
   - It solves 114/114.
   - Against the reference gate GA2, the median time per run is 0.99x, total time 0.91x, total iterations 0.77x.
   - G2 has **not** been run on cube lift. Its flags differ from recipe S1 only by the missing shape rounding. Adopting it
     is a decision for the user (section 8).
4. **Carry is not reachable from the stored z-heavy plans** (C-0: 0/20).
5. **Seed-to-seed and run-to-run noise is about ±2-3 solves per 20 seeds.**
   - GPU runs are not reproducible: iteration counts differ even on round-0 solves.
   - Repeated CPU censuses straddle on different seeds.
   - Only differences of 4 or more per 20 seeds, or pooled 40-seed differences, can be read.

## 1. Workstream R: confirm the recipe and port it

### 1.1 Solve counts (GripperCubeLift)

| Label | Recipe, device | Seeds 0-19 | Seeds 20-39 | Notes |
|---|---|---|---|---|
| NSU1 (previous session) | S2, CPU | 12 | — | reference |
| NSU1, E-R1 | S2, CPU | — | **8** (21, 25, 26, 27, 30, 33, 35, 36) | fails R1's bar of 10 -> fallback FR-1 |
| NSU1g | S2, GPU | **14** (misses 1, 4, 5, 10, 14, 17) | — | miss median 2292 iterations |
| NSU1S, E-R2 | S2 + `autobestsim` | 10 | — | the simulated hand-off is not better (R2 holds) |
| PS3, E-R3 | capsule recipe | — | 17/20 (capsule) | meets its bar of 17; T3 holds |

S2 pooled: 20/40 on CPU. That meets the plan's 22/40 only if the GPU 14/20 is counted, and against the old best of 14/40,
22/40 is p = 0.11 anyway. Rows are in `results/se/full.jsonl` (GPU and NSU1S) and `results/se/full_c.jsonl` (CPU, seeds
20-39).

### 1.2 Port to the bench driver (plan 4.3)

`../handoff_2026-11-23_bench/scripts/lfddp_v_bench_next.py`, selected with `LFV=next`. The original is backed up at
`results/lfddp_v_bench_pre_stage.py.bak`.

- **How it was made:** generated from `scripts/lfddp_v_dump_rx.py` *before* the effort-scaling edit, by stripping the dump
  instrumentation (`_DUMP`, `_dump(`, `IP_TRACE`, `SEEDS`, `STOP_FIRST`, `_StopFirst`, `DUMP_MAX`, the trace print).
- **What it adds:** the remaining diff against the bench driver is exactly the intended features: `--ip-guard-tau`, the
  plan-best store, the `BLUR_SCHED` two-stage, `HESS_SCHED` and `--reexplore`.
- **What it leaves out:** it has no `--effort-amin` / `--effort-amax` and no `ev_r0` row field.
- **Checks U-R1 and U-R2:** the bench driver and the port, and the dump driver and the port, give identical rows on:
  - cube seed 0 with four cycles;
  - capsule seed 3;
  - recipe S1 on cube seeds 6 and 15;
  - recipe S2 on seed 6.

### 1.3 Gates (old examples; rows in `../handoff_2026-11-22/results/vcycle/gateO.jsonl`, labels GA2 / GN1 / GN2)

The gate runs on a GPU (vgate set + knob + AllegroPen x2 + AllegroCube 0:2) through `scripts/gateN.sh`, the copy of
`gateA.sh` with `LFV=next`. The flags are V14's plus `$EXTRA`.

| Gate | EXTRA | Solved | Time, median per run | Time, total | Iterations, total |
|---|---|---|---|---|---|
| GA2 (reference, earlier session) | bench driver | 114/114 | 1 | 1 | 1 |
| GN1 = G1 | `--ip-guard-tau 0.3` | 114/114 | 1.085 | 1.07 | 1.00 |
| **GN2 = G2** | `--ip-guard-tau 0.3 --handoff-from autosim` | **114/114** | **0.99** | **0.91** | **0.77** |

Per task (GN2 total time against GA2):

| AllegroBallTableHard | AllegroCube | AllegroPen | FingersHardLong | Fingers | PushBox2d | PushMultiSphere2d | PushSphere2d | PushSphere2dHard | Knob |
|---|---|---|---|---|---|---|---|---|---|
| 0.97 | 1.08 | 0.71 | 1.02 | 0.94 | 0.91 | 0.90 | 0.92 | 0.93 | 0.93 |

- **G1** is borderline on T4: the median is within +10%, but AllegroCube is 1.25x and FingersSphere2dRandomized 1.20x.
- **G2** passes T4 clearly. The fall in iterations shows its speedup is not just node load; GA2 ran on a different node.
- Because G2 passes, FR-2 (apply tau 0.3 only when a blur is configured) is not needed.

## 2. Workstream X: patient re-exploration

### 2.1 Code

`scripts/lfddp_v_dump_rx.py` is the staged copy of `lfddp_v_dump.py`, selected through `scripts/plfv_dump.py` with
`LFV=dumprx`. Backups are `results/lfddp_v_dump_pre_reexplore.py.bak` and `results/plfv_dump_pre_reexplore.py.bak`.

**New flags:**
- `--reexplore N`
- `--reexplore-mode a|b|c` (default c)
- `--reexplore-exit 0|1`

**When a re-exploration triggers:** all of the following hold.
- Round 0 only: not an LPEC round, no `U_from`, `warm == 'pip'`.
- `r_inc >= 0.01`.
- There has been no meaningful response: `r_inc > (1 - tau_guard) * r0`.

**What it does:**
- **Start:** mode c restarts from the plan-best iterate's controls. Modes a and b start from zero controls, and mode a
  alternates the curvature weight.
- **Exploration:** it calls the first-exploration routine again with `guard_first`, then hands off by the usual rule.
- **Ladder:** it resets the ladder and the LFDDP state.
- **Budget:** it adds `v_budget` to every budget check (`bx`).

**Logging:** events `reexplore-<hand>`, `rx-handoff` and `rx-count`. Row fields `ev_r0` and `reason_r0` were added after
XC1 started, so XC1's rows lack them. With `--reexplore-exit 1` the run ends with reason `rx-exit` and skips LPEC.

**Unit checks:**
- U-X1: `--reexplore 0` gives a row identical to the old driver.
- U-X3: a second guarded exploration appears in `streams`, and the incumbent stays monotone.
- U-X2's premise failed: seed 6 did not solve in round 0 on CPU. GPU non-determinism also rules out an identity check on
  GPU.

**Mechanism observed:** started from the plan-best iterate, which is already in contact, the blurred stage stops itself
within 26-39 iterations. In practice mode c is therefore a fresh true-normal stage-2 restart plus a fresh ladder.

### 2.2 Results (S2 + re-exploration)

| Label | Seeds 0-19 | Seeds 20-39 | Total | Misses: median iterations | Notes |
|---|---|---|---|---|---|
| NSU1g (matched GPU baseline) | 14 | — | — | 2292 | |
| XC1, `--reexplore 1`, mode c | 12 | 8 | 20/40 | 2480 | 5 solved after the re-exploration (6, 7, 14, 15, 18); only seed 14 was not already solved by NSU1g. Seeds 20-39 solve exactly E-R1's 8 seeds |
| XC1E, + `--reexplore-exit 1` | 8 | 8 | 16/40 | **573** | 25 runs entered the re-exploration, 1 was solved after it |

**Verdicts:**
- **X2 is falsified for mode c:** XC1 gains nothing on its matched baseline (−2 on seeds 0-19).
- **X4 is falsified:** the early exit meets T2 (miss median 573 <= 1200) but loses solves. It cuts exactly the runs that
  convert in later fidelity cycles (6, 12, 14, 15, 18 on seeds 0-19).
- **Modes a and b were not run** (decision item 1). The P-X checks below say they would add little.

### 2.3 Checks P-X1 / P-X2 (censuses on S2's 19 CPU misses, seeds 0-39)

| Census | Missed seeds that end with a straddle |
|---|---|
| Other curvature weight (GH1, `--ip-hess 0.5`) | 7 / 19 (10, 13, 16, 17, 20, 31, 32) |
| Same weight run again (GW1b on seeds 0-19, GW1 on 20-39) | 8 / 19 (16, 17, 28, 29, 31, 32, 34, 38) |
| Union | 11 / 19 |

- **P-X1 fails:** fewer than half of the misses straddle.
- **X3 is falsified:** the other weight is no better than a second draw.
- **X1 survives:** FX-1 is not triggered, since at least a third of the misses straddle.
- **The best plausible gain from modes a and b is about 3-4 of 40,** far short of the +12 that T1 needs.

## 3. Workstream D: the discovery ceiling

### 3.1 D-1: why the IP stops itself (`scripts/an_selfterm.py`, `results/se/d1_selfterm.txt`)

The GW1 and GH1 censuses on seeds 0-19 have 19 explorations that stopped with IP status 5 or 6 (GW1 9, GH1 10).

| Class | Meaning | Count |
|---|---|---|
| S-a | stops while a straddle exists and contact forces grow in the blurred model | **10** (12 counting straddles still forming) |
| S-b | rare | 2 |
| S-c | appears only with `--ip-hess 0.5` | 3, all early (before iteration 60) |
| other | | 4 |

- **D1 holds.** The failure is abrupt once the forces grow, so the stage switch is the right remedy.
- **The fixed switch is often too late.** Onset comes before iteration 320 in 7 of the 10 S-a runs. The lag from first
  straddle to onset has a median of 104 iterations (GW1) and 76 (GH1).
- **Implication for curvature:** use full curvature before iteration 60 (`HESS_SCHED=1:60:0.5`).
- 2-3 seeds per census lose their straddle before the end; all of them are IP-stopped.

### 3.2 D-2: jaw collapse on hard seeds 4, 5, 10, 14 (S2 stage 1, cap 400; dumps `results/se/D2*_{seed}.pkl`)

| Arm | What changes | Straddle ever / at end | Jaw collapses | IP failures |
|---|---|---|---|---|
| D2B | baseline | 1 / 1 | 2 | 2 |
| D2RJ10 | jaw effort weight ×100 (R 0.1 -> 10; acquisition ratio a 5.5 -> 0.055) | **3 / 2** | 0 | 2 |
| D2RJ100 | ×1000 | 2 / 2 | 1 | 0 |
| D2CP | coupled jaws (`FULLLAW`, equality constraint) | 2 / 1 | 1 | 3 |

- With RJ10, seed 14 straddles, and on seed 10 the cube lifts 51 mm inside the exploration.
- D2 is not supported: coupled jaws still collapse and fail.
- The coupled-jaw dumps needed a fix in `scripts/an_geo.py`: the force reshape now truncates to a multiple of 4. The backup
  is `results/an_geo_pre_fulllaw.py.bak`.

### 3.3 Generalising D-2: `--effort-amax` (in `lfddp_v_dump_rx.py` only)

- **Rule:** the acquisition ratio is a_i = ip_mu / (R_ii · range_i²). During the first exploration only, each actuator's
  effort weight is multiplied by rho_i = a_i / amax wherever a_i > amax. The matrix R becomes R ∘ sqrt(rho rhoᵀ).
- **Variants:** `--effort-amin` applies the opposite scaling, and `--effort-act` restricts the change to chosen actuators.
- **Logging:** the run prints an `EFFORT rho ... acq ...` line.

Censuses on seeds 0-19 with GW1's flags (S1 stage 1, cap 400, CPU):

| Census | Jaw rho | Straddle ever | At end | IP status != 0 | Seed 10 / 14 |
|---|---|---|---|---|---|
| GW1b (baseline) | 1 | 14 | 9 | 11 | no / no |
| GA11, amax 1.1 | 5.0 | 16 | 9 | 9 | no / no |
| GA03, amax 0.3 | 18.5 | 16 | 10 | 11 | yes (iteration 205) / no |

Within noise. At these amax values the jaws get only 5-18x, not D-2's 100x. A rule strong enough to reproduce RJ10 would
amount to a hand-tuned jaw weight.

### 3.4 D-3: curvature weight during discovery

| Census | Straddle ever | At end | IP failures |
|---|---|---|---|
| GC03, `--ip-hess 0.3` | 7 | 6 | 15/20 |
| GC07, `--ip-hess 0.7` | 15 | 10 | 12/20 |

- GC03 fails FD-3.
- GC07 is the same as baseline.
- Curvature weights other than 1 and 0.5 are ruled out.

D-2's yaw part (Yaw22) was skipped.

## 4. Workstream C: carry

**C-0:** phase 2 of the carry (`GripperCapsuleCarry`) was started from the stored z-heavy discovery plans. Rows are in
`results/se/c0.jsonl`, plans in `results/se/C0Z*_{seed}.pkl`.

| Arm | Solved | Final true metric |
|---|---|---|
| C0Z10 (from the CCZ10 plans) | 0/10 | 0.59-0.77 |
| C0Z30 (from the CCZ30 plans) | 0/10 | 0.64-2.73 |

- **C1 is falsified.** With the true weights restored, the z-first grasp does not lead to a carry.
- I did not check whether the grasp survives the first refinement excursion; the dumps would show it.
- **Next would be C-1** (z-heavy weights in the first exploration), which is decision item 2. C-2 and plan 9.2 were not run.

## 5. Workstream A: Allegro bar lift

| Item | Result |
|---|---|
| P-A1 balance-point check (`scripts/an_balance.py`, `results/se/pa1_balance.txt`) | The R·u form passes 4/10 and 6/10; the 2·R·u form 8/10 and 7/10. It does not separate the hypotheses, so it was treated as fallback FA-1 |
| E-A1: finger effort ×0.1 / ×0.01 (`mech_tasks.py`: `AllegroBarLiftRF01`, `RF001`, which scale R[6:, 6:]) | Thumb travel unchanged (0.04-0.56 rad in both); thumb 20-45 mm from the bar; 0/10 within 6 mm. **A1 falsified**, E-A2..E-A5 skipped |
| FA-1: `--ip-hess 0.5`, cap 480 (label FA1H) | Thumb within 6 mm on 2/10 (seeds 6, 9; thumb joint thj3 −0.86 on seed 9), against 1/10 at baseline. Far short of T6 (6/10) |

The next idea is a thumb-only far-field margin. It is a contact-law patch and was not built.

The acquisition ratios for both tasks are in `pa1_balance.txt`:
- **Allegro:** finger joints a = 0.015-0.11, wrist yaw 0.024.
- **Cube gripper:** jaws a = 5.5, wrist z 1.1, wrist x/y 0.28, wrist rotations 0.024-0.098.

## 6. Remaining cube failure modes

1. **No two-sided grasp forms (about half the misses).**
   - **Jaw collapse:** the main mode on seeds 4, 5, 10, 14. Stiffening the jaws (×100) fixes 3 of the 4 hard seeds; a
     general rule at 5-18x does not.
   - **Edge stall:** a pad stalls on an edge or corner. A flat face gives no continuous path to the opposite face, unlike a
     round object, and the solver is badly conditioned there; see `HANDOFF_curvature_and_patience.md` section 15. This is why
     the capsule reaches 17/20 on new seeds and the cube 8/20.
2. **A grasp forms, but the blurred stage's IP stops itself (S-a, 10-12 of 19).** The fixed switch at iteration 320 is too
   late for 7 of 10 such runs. **Cheapest next step:** switch to the true-normal stage on an event, such as the first
   straddle (or opposed true-law forces), or on an IP stall, instead of at a fixed iteration. That is a schedule change
   inside one exploration, so it stays within the constraints.
3. **A grasp exists at the end of the exploration but never converts (roughly a third of misses: 7-8 of 19 straddle).**
   Neither re-exploration nor later cycles convert these. Plan 9.2 (stage 2 from several stage-1 iterates) targets this mode;
   it needs a decision.
4. **Noise:** ±2-3 per 20 seeds (section 0, item 5).

## 7. Files touched (all backed up first)

| File | Change | Backup |
|---|---|---|
| `scripts/lfddp_v_dump_rx.py` (new) | `--reexplore*`, `--effort-amin/amax/act`, `ev_r0`, `reason_r0` | `results/lfddp_v_dump_pre_reexplore.py.bak` |
| `scripts/plfv_dump.py` | `LFV=dumprx` | `results/plfv_dump_pre_reexplore.py.bak` |
| `../handoff_2026-11-23_bench/scripts/lfddp_v_bench_next.py` (new) | the port (section 1.2) | `results/lfddp_v_bench_pre_stage.py.bak` (the bench driver, unchanged) |
| `scripts/mech_tasks.py` | `_rfing`, `AllegroBarLiftRF01` / `RF001` | `results/mech_tasks_pre_staged.py.bak` |
| `scripts/gateN.sh`, `scripts/gateN_job.sh` (new) | `gateA.sh` on `LFV=next` | — |
| `scripts/an_geo.py` | `FULLLAW` force reshape | `results/an_geo_pre_fulllaw.py.bak` |
| `scripts/an_balance.py`, `scripts/an_selfterm.py` (new) | P-A1, D-1 analyses | — |

- **`lfddp_v_bench.py` has not been replaced.** Replacing it with `lfddp_v_bench_next.py` is part of decision item 1 in
  section 8.
- **Results:** job files `results/se/w*.txt`, logs `results/se/logs/`, dumps `results/se/*.pkl`. Rows:
  - `results/se/full.jsonl`: GPU, NSU1S, XC1 seeds 0-19, XC1E;
  - `results/se/full_c.jsonl`: E-R1, XC1 seeds 20-39, PS3;
  - `results/se/ux.jsonl`, `ur.jsonl`: unit checks;
  - `results/se/c0.jsonl`: C-0.
- **Analysis:** for straddle counts, run `python3 mujodico/docs/handoff_2026-11-25_mech/scripts/an_geo.py
  mujodico/docs/handoff_2026-11-25_mech/results/se <label> GripperCubeLift 0:20` from the repo root with `.venv` active.
- **Operations:**
  - Dispatch: `salloc --no-shell`, then `scripts/dispatch_q.sh <alloc> <jobfile> P` (1-core sbatch dispatchers).
  - The per-user GPU-minutes cap (`MaxGRESRunMinsPerUser`) is shared with other sessions; ask for `-t 2:00:00` when a third
    H200 pends.
  - With duplicate flags, the first occurrence wins, and `run_dump.sh` drops fixed flags that a job line overrides.

## 8. Decisions for the user

| # | Item | Recommendation |
|---|---|---|
| 1 | Adopt G2 (`--ip-guard-tau 0.3 --handoff-from autosim`) and replace `lfddp_v_bench.py` with the port | Yes for the old examples. First measure G2 on cube lift seeds 0-39, about 40 minutes on one H200, so the cube default is known |
| 2 | Event-triggered stage switch (section 6, item 2) | Not a decision item under the constraints; the next solver experiment |
| 3 | Jaw-only stiffness during discovery (D-2 RJ10) | Your call: it works on the hard seeds but is close to a hand-tuned weight |
| 4 | Plan 9.2: stage 2 from several stage-1 iterates | Targets failure mode 3; multi-start, so it needs a go-ahead |
| 5 | Carry C-1 (z-heavy weights in the first exploration) | C-0 says the grasp does not survive; C-1 is the remaining carry test |
| 6 | Closure confined to the first exploration (plan 9.1) | A cost term. The 2026-11-24 closure arms reached 15-18/20 on cube lift (KJ1, KJ1P, KJ1Q), but closure falls under "no contact-prescribing costs" |
| 7 | Re-exploration modes a and b | Do not run; P-X1 is about equal to P-X2 |
