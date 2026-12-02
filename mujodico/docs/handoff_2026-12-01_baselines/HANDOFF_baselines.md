# Baselines for the paper's examples (2026-12-01)

Seven baselines, one harness, one judge. Status: **all implemented and smoke-tested on CPU; no full runs yet**
(IMPACT GPU planar_push done, 0 solved). Per-method details, install steps, and full deviation lists are in `NOTES_<method>.md`.

## Harness
- `scripts/bl_common.py`: task registry (every paper task name), honest judge = open-loop execution under the true law
  (TGATE 0.5 mm true law only + TRUE_STEP=sap) at dt and dt/2; held metric r_H (last 5 steps, object-only) for
  Gripper*/AllegroBarLift*. Verified: reproduces `finejudge_law.py` exactly (FPJMR GripperCubeLift s42: 29.8531 -> 1.9094).
- `scripts/run_baseline.py --method M --task T --seeds a,b | --suite {gate,multistroke,grasp,planar_push} --label L`
  (resumes; rows with inline plans in `results/L.jsonl`). `scripts/summarize.py` prints the table.
- `AGENT_CONTEXT.md`: rules the implementations followed (no package edits; ext code in
  `/storage/ice1/5/3/gchou3/ext_baselines/`; quota).

## Baselines

| Baseline | Code | Applies to | Python | Notes |
|---|---|---|---|---|
| LMS+IPPAS (2611.28512) | official = this repo's `IppasLiftedMultipleShooting`, paper config (150 its) | all tasks | `.venv` | `methods/lms_ippas.py` |
| IMPACT (2605.09127) | official solver core via the JAX fork `wei-chen-li/IMPACT` @0740b67 (core = author repo @092af26) + repo wrapper `ImpactContactImplicit`; Table II settings | all tasks | `ext_baselines/venvs/impact` | `NOTES_impact.md` |
| CMA-ES | pycma 4.6.0 (reference impl.), 10 knots/actuator, IPOP restarts (9), objective = task cost under the judge law, vmapped rollouts | all tasks | `.venv` | `methods/cmaes.py` (doc in module) |
| MCTS+IPOPT | reimplementation (CoMET's baseline): UCT over face-mode orders + mode-fixed NLP, IPOPT 3.14 (casadi's libipopt via ctypes) | planar push (pair vocabulary for gripper/Allegro not built) | `.venv` | `NOTES_mode_search.md` |
| CoMET (2609.21803) | reimplementation (no code released): Alg. 1 + vmapped proximal AL Gauss-Newton evaluator; CPU budgets shrunk (D8) | planar push | `.venv` | `NOTES_mode_search.md` |
| GCS-SDP (2402.10312) | official `bernhardpg/planning-through-contact` @505ddee (rss24 branch), drake 1.40 + MOSEK; plan -> xfer_pusht tracker | PushBox2d, PushT2dHard | `ext_baselines/venvs/ptc` | `NOTES_gcs_sdp.md` |
| SPOT (2502.02829) | official `ComputationalRobotics/SPOT` @fa76c71, MOSEK 11; IPOPT stands in for TSSOS refinement; plan -> xfer_pusht tracker | PushBox2d, PushT2dHard | `.venv` + `ext_baselines/pydeps_spot` | `NOTES_spot.md` |

## Smoke results (CPU, loaded node; success = r <= 0.01 open loop under the true law)

All 0 solved. Representative r:

| Baseline | PushBox2d s0 / s1 (/ s2) | PushT2dHard s0 (/ s1 / s2) | other |
|---|---|---|---|
| LMS+IPPAS | 0.197 / 0.016 | | |
| CMA-ES (200k evals, ~3 min) | 0.292 / 0.455 | | |
| IMPACT (1500 s cap, not converged) | 0.397 / 0.544 | 3.16 | Fingers s0/1 0.066/0.052; GripperCubeLift s40 0.64 |
| MCTS+IPOPT | 0.481 / 0.399 | 3.28 | with optional tracker (not part of method): box s1 0.0072 |
| CoMET (shrunk budgets) | 0.066 / 0.243 | 2.87 | |
| GCS-SDP (world tracker) | 0.028 / 0.20 / 0.44 | 1.77 / 2.87 / OOM | |
| SPOT | 0.143 / 0.259 / 0.140 | 0.186 / 0.061 / 0.032 | |

Main failure causes (diagnosed): smoothed/relaxed plans not executable under the true law (LMS, MCTS, IMPACT not
converged); flat landscape before contact (CMA-ES); model mismatch with our dynamic frictionless pusher and horizon
(GCS-SDP: 20-26 s plans for a 4 s horizon, sticking-corner T plans; SPOT: optimum stops short of goal in its own model).

## Open decisions for the user
1. SPOT / GCS-SDP: keep the official formulations (0 successes expected) or adapt (SPOT cost / free-travel mode;
   GCS-SDP longer horizon). Adapting moves them away from "official".
2. Memory: push-T needs 15-18 GB per process (SPOT, GCS-SDP) -> compute node, one seed at a time.
3. CoMET at paper budgets needs a GPU (est. 4 h CPU per box seed); MCTS+IPOPT wants a 16-core node.
4. Generic contact-pair mode vocabulary for gripper/Allegro (MCTS/CoMET) not built; sketch in NOTES_mode_search.md.

## IMPACT GPU (per-stage Jacobian, H100; details NOTES_impact.md)
- ~2.3x faster per GN step than per-stage CPU. planar_push: PushBox2d 0/6 (med r 0.48), PushT2dHard 0/6 (med r 1.84).
  Converged runs end at non-goal local optima (plan_goal ~= judged r), so the failure is the solver, not the judge.
- gate: 2/114 rows before the 3.5 h allocation expired (Fingers HardLong 0.41/0.25, 1500 s cap each); full gate
  ~48 GPU-h serial.
