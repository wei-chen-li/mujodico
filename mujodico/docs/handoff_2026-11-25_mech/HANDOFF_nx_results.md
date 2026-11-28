# nx batch results (2026-11-27): lift steps 1-5, stack steps 1-3

Follows HANDOFF_collapse_and_restoration.md. All 110 queue lines finished; all nx allocations released.
Results: `results/nx` (rows in logs / full.jsonl, plans in `plans/`, dumps `{LAB}_{seed}.pkl`). Backups of edited files: `results/nx/bak/*_pre_nx.py.bak`.

Recount: `python3 scripts/nx/rows.py` ; stack classes: `scripts/nx/an_stack.py results/nx K2 KJI KPJMR KI15 KI30 KZ10` (repo root .venv).

## Arm definitions
- COM = `JAX_PLATFORMS=cpu LFV=dumprp DUMP_KINDS=ip,pb IP_TRACE=1 ROUND_SPLIT=1 ROUND_G=0.001 ROUND_GJ=0 BLUR_SCHED=1:320:100`
- F = `--ip-guard 1 --ip-cap-first 330 --ip-guard-tau 0.3 --handoff-from autobest`; J = `--effort-amax 0.1 --effort-act 6,7`
- FPJMR = `PLAN_MODEL=GripperCubeLiftM03 PLAN_STAGE=2 STAGE2_SIM=1 ROUND_MODE=ncorep` + F + J + `--ip-reproject 8`
- FJI2 = `PLAN_INERTIA=10 PLAN_STAGE=2 STAGE2_SIM=1 ROUND_MODE=ncore` + F + J; S2 = `ROUND_MODE=ncore` + F
- FPJMRI = FPJMR + `PLAN_INERTIA=10`; FPJMRL = FPJMR + `--ip-readout lqr --ip-ro-scope all`;
  FPRMP = FPJMR + `RAMP_MODEL=GripperCubeLiftM06 RAMP_N=100` (M03 -> M06 -> true); FP5R = FPJMR with M05; FJI2R = FJI2 + `--ip-reproject 8`
- Stack (GripperCubeStack s0-19): K2 = S2; KJI = FJI2; KPJMR = FPJMR with GripperCubeStackM03; KI15/KI30 = KJI + `ICE_MU=0.15/0.3 ICE_STAGE=2`
  (slippery table in the stage-1 exploration model only); KZ10 = KJI + `ZEX_K=10` (cube-A z weight x10 in the first exploration only; C-1, user-approved exception to no-cost-shaping).

## Lift (GripperCubeLift, 40 seeds each)
| arm | seeds | solved | p (Fisher) | median time solved | misses |
|---|---|---|---|---|---|
| FPJMR | 40-79 (unseen) | **34/40** | 3e-7 vs S2 11/40 | 172 s | 40 46 50 52 55 78 |
| FPJMRL | 0-39 | 35/40 | 0.76 vs FPJMR 33/40 | 376 s | 1 7 11 27 39 |
| FPJMRI | 0-39 | 33/40 | 1.0 | 329 s | 1 2 12 17 27 29 39 |
| FPRMP | 0-39 | 32/40 | 1.0 | 184 s | 1 7 9 17 27 29 38 39 |
| FP5R | 0-39 | 32/40 | 1.0 | 301 s | 1 5 7 8 13 14 31 39 |
| FJI2R | 0-39 | 31/40 | 1.0 vs FJI2 30/40 | 424 s | 1 5 14 16 17 29 31 38 39 |

- FPJMR generalises: 34/40 unseen (FPJM 33/40 unseen, S2 11/40). Re-projection adds nothing measurable (+1 in two places).
- No lift step-1/2/3 modifier beats FPJMR; LQR read-outs +2 at ~2x time. Seeds 1 and 39 fail in every arm; 27/29/17 in several.
- Identity (step 5): dumprx and dumprp rows identical on S2 seeds 0-1 (0.006046109002271075 / it 231 / ip 340; 0.5520490280473497 / 845 / 1754).
- FJI2 misses (step 4): stage 1 straddles 9/10 but planned lift only 7-13 mm; at the stage-2 switch to true inertia 7/10 enter restoration (inf_pr 1e1-2e2) and jaws collapse; 3 stay feasible at plan metric ~0.57.

## Gate GJ (step 5: jaw-hold ported to lfddp_v_bench_next.py, all actuators)
GN2 + `--effort-amax 0.1`: 114/114, 49 min. vs GN2: median time 1.006, total time 1.12, total its 1.27.
Regressions: AllegroCube t 1.26 (its 2.37), AllegroPen 1.29 (0.92 vs GA2, noise), FingersHardLong 1.32; Knob 0.79.
Verdict: borderline (like G1). Keep jaw-hold as an opt-in task flag, not a global default.

## Stack (all 0/20 solved, 120 runs)
| arm | classes |
|---|---|
| K2 | PUSH 20 |
| KJI | PUSH 20 |
| KPJMR | PUSH 19, CARRY 1 (s1) |
| KI15 | PUSH 20 |
| KI30 | PUSH 20 |
| KZ10 | PUSH 19, CARRY 1 (s17) |

- PUSH basin: A slid 130-260 mm along the table into B, ends at table height (z ~-50 mm from goal), metric 0.3-0.7, B shoved 20-40 mm; the "lift" 15-60 mm is A tipping/riding up B's side.
- The two carries are real grasp-and-carry plans that never clear B: KPJMR s1 lift max 23 mm, ends xy 25 mm / z -43 mm off; KZ10 s17 lift max 34 mm, ends xy 20 mm / z -40 mm off, B untouched.
- Conclusion: none of jaw-hold, inertia x10, light cube, slippery exploration table, or z-heavy first-exploration cost moves stack discovery out of the push basin. Stack needs something other than these discovery-model homotopies.
