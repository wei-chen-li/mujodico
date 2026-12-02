# NOTES: SPOT baseline (Kang, Liu, Yang, RSS 2025, arXiv 2502.02829)

Method module: `scripts/methods/spot.py` (make/solve). Smoke rows are in `results/spot_smoke.jsonl` (labels `spot` and
`spot_dt02`). Logs are in `logs/spot_smoke_*.out`, and the MOSEK logs per seed are in `logs/spot_<task>.log`.
`results/spot_dbg.jsonl` holds two debug rows (box s0, T s0, same config as `spot`).

## Build (official code)
- Repo: https://github.com/ComputationalRobotics/SPOT, commit **fa76c71d9a0bca8375372ffad75fd14333e9b8e3** (2026-02-18,
  the "NumPoly" Python interface). Cloned with `--depth 1` to `/storage/ice1/5/3/gchou3/ext_baselines/SPOT`.
- Dependencies were installed without conda and without a separate venv. They go into a `--target` directory used only
  by spot.py (spot.py puts it on `sys.path`; the main `.venv` is not changed):
  `PIP_CACHE_DIR=/tmp/$USER/pipcache .venv/bin/python -m pip install --no-deps --target ext_baselines/pydeps_spot mosek pybind11`
  This gives MOSEK **11.2.9** (the README asks for 10.0; the low-level API calls they use are unchanged) and pybind11 3.1.0.
  The license is `~/mosek/mosek.lic` (MOSEKLM_LICENSE_FILE is set by spot.py).
- Eigen: Eigen 3.4.0 has no system copy, so its headers only (`Eigen/` + signature file) are in `ext_baselines/eigen3/include/eigen3`.
  `ext_baselines/eigen3/share/eigen3/cmake/Eigen3Config.cmake` is a 9-line config I wrote that defines `Eigen3::Eigen`.
- Build:
  `cd SPOT/SPOT/PYTHON && mkdir build && cd build && cmake .. -DPYTHON_EXECUTABLE=ROOT/.venv/bin/python
   -Dpybind11_DIR=ext_baselines/pydeps_spot/pybind11/share/cmake/pybind11 -DEigen3_DIR=ext_baselines/eigen3/share/eigen3/cmake && make -j8`
  This takes 16 s with gcc 12 and /usr/bin/cmake. Afterwards I deleted the build tree except `CSTSS_Python_pybind.so`.
- File count I added: SPOT 151 + pydeps_spot 144 + eigen3 393 = **688 files** (~25 MB).
- Official examples, run unchanged (`PYTHONPATH=ext_baselines/pydeps_spot`, cwd /tmp/$USER/spot_runs, all 16 cores):
  | example | lower bound | paper | MOSEK s | wall | peak RSS |
  |---|---|---|---|---|---|
  | pushBox_Python.py (N 30) | 11.98378 (OPTIMAL) | 11.9789 | 33 | 37 s | 1.0 GB |
  | pushT_Python.py (N 30) | 6.16132 (OPTIMAL) | 6.0987 | 157 | 2:49 | **11.4 GB** |
  The pipeline and MOSEK work. The T bound differs from the paper by 1%. The Python example uses dc = 37/14 and the
  NumPoly builder, and the paper probably used the MATLAB version, so the problems may not be identical.

## Pipeline per seed (what spot.py runs)
1. **POP.** These are adapted copies of the example functions (`get_eq_init`, `get_eq_dyn`, `get_ineq_dyn(_split)`),
   with their objective (`if_smart_loss=False`), the scaled variables (s_max 0.6, px_max, py_max, F_max), fc_min 0.7,
   the box/T face modes lam_i (binary, one-hot, frictionless: zero tangential force), the summed (box) or
   `if_sum_eq/if_sum_ineq` (T) forms, and their hand-made cliques. The instance is our seed's slider start pose. The goal
   is the origin with yaw 0, which is ours and also theirs.
2. **Relaxation.** `CSTSS_pybind` uses kappa 2, SOS, cs_mode **MD**, ts NON, as in both examples. With cs_mode MD, the
   C++ code computes min-degree cliques and **ignores the hand-made `params['cliques']`**, which are used only with
   `cs_mode="SELF"`. The examples behave the same way. This gives 209 cliques (max 8) for the box and 211 (max 13) for the T.
3. **Extraction.** `robust_extract_CS`, `ordered_extract_CS` and `naive_extract` run as in the examples. The random
   combination in the robust extraction is seeded with the seed.
4. **Refinement.** The official refinement is `TSSOS.local_solution(startpoint = extracted v)` in Julia
   (`MATLAB-examples/Push*_tssos.jl`), with the redundant equalities removed by `eq_mask` ("mask the redundant equality
   constraints for local solvers", PlanarHand_test.m). We have no Julia, so the **stand-in** is IPOPT (casadi 3.8.2)
   on the same cleaned polynomials with the same eq_mask, run from each of the 3 extractions. The plan is the converged
   refinement (violation < 1e-5) with the lowest objective. Without the mask, IPOPT stops with
   "Not_Enough_Degrees_Of_Freedom" (425 equalities for 424 variables on the box).
   Gap = |ub - lb| / (1 + |ub| + |lb|).
5. **Transfer.** This is the closed-loop tracker from `handoff_2026-12-01_pop/scripts/xfer_pusht.py` (`TrueLaw`,
   `track(frame='body')`, the same as R2P/E1). It does deadbeat tracking of the planned body-frame pusher point on the
   simulated slider, adds force feedforward F_true/kv, and clips to ±0.5. It runs under the honest true law and is
   recorded as open-loop us[H, 2]. The schedule (`schedule_spot`) works like this. SPOT step k holds the body point p_k
   for dt with force F_k. Whenever p_k changes (the approach from the pusher start, a face switch, or a slide along a
   face), the pusher first moves there at 0.4 m/s along a visibility-graph route around the slider inflated by r. The
   slider is held at its step-start pose during that move. The route functions are copied from xfer_pusht with the
   geometry as a parameter, because xfer_pusht has the T hard-coded.

Config (label `spot`): N 30, dt 0.1 (their horizon: 3 s of plan), kappa 2, SOS, MD, ts NON, all objective weights from
the examples (box: F_coeff 1, continuous 0; T: F_coeff 0.5, continuous 0.2; final_penalty 10), eta 0.99 (box,
relative) / 0.01 m (T), MOSEK `num_threads` 8, IPOPT max_iter 3000.

## Deviations (all of them)
1. **Physical constants are mapped to our dynamics.** SPOT's model is quasi-static: ds = dt R F and
   sin(dθ) = dt/(c r) (p × F). Our slider is viscous with no ground: slide damping 20, hinge damping 0.4 about the body
   origin, which is the joint. With F_SPOT = F_true / 20 in velocity units, translation matches exactly and
   c·r = 0.4/20 = 0.02. So c = 0.02 / r, with r from their formula. Their values are c 0.3 (box) and 0.6 (T).
   Lags that are ignored: the box has m / 20 = 0.24 s and the T 0.126 s, which is comparable with dt 0.1. The closed-loop
   tracker absorbs these lags.
2. **F_max is 1/6** (velocity units; theirs is 1). Steady pushing with the velocity servo (kv 10, |u| ≤ 0.5) gives a
   slider speed of at most u / 3. Their objective uses the scaled F/F_max, so the relative cost weights are unchanged.
3. **Geometry.** The box has half sizes (0.15, 0.08) where theirs are (0.05, 0.1). The T has l = 0.06 and dc = 2.5
   measured from the joint (bar y 0.03..0.09, stem y -0.15..0.03); theirs has l = 0.05 and dc = 37/14. Our pusher is a
   sphere with r = 0.03 and theirs is a point. The face equalities are therefore written for the pusher **centre** on
   the slider inflated by r. The face extents stay the real faces' extents (box: eta·a; T: ±eta). On the T, the
   concave corners under the bar are shrunk by r. Frictionless contact means p × F is unchanged by the offset.
   px_max and py_max are rescaled to the inflated extents.
4. **Horizon.** The plan covers N·dt = 3 s (theirs). Our horizons are 4 s (box) and 7 s (T). SPOT does not model the
   pusher, so the approach and the face-switch transit happen **outside** the plan, in the transfer. On the box they
   push the executed schedule past the horizon on every smoke seed: T_plan 5.5–8.8 s against 4 s, so the rollout is
   cut off before the plan finishes. On the T it is 4.7–6.5 s against 7 s.
5. **Refinement** uses IPOPT/casadi instead of TSSOS.local_solution (Julia + Ipopt via JuMP). It is the same POP, the
   same eq_mask and the same start points.
6. **MOSEK version** is 11.2.9 instead of 10. The thread count is capped at 8 by wrapping `mosek.Task.optimize` from
   spot.py; their files are untouched.
7. **Variant `spot_dt02`** (diagnostic only): dt 0.2, so the plan covers 6 s. Everything else is the same.

## Smoke results (honest judge; r = r_T; success if r ≤ 0.01)
| label | task | seed | success | r (dt) | r (dt/2) | lb | ub | gap | modes (face per step) | plan goal* | T_sched s | solve s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spot | PushBox2d | 0 | no | 0.143 | 0.143 | 9.474 | 9.474 | 4.5e-6 | 1×11, 2×19 | 0.086 | 5.51 | 31 |
| spot | PushBox2d | 1 | no | 0.259 | 0.260 | 9.938 | 9.938 | 2.1e-5 | 1,2,1,2 | 0.211 | 8.76 | 31 |
| spot | PushBox2d | 2 | no | 0.140 | 0.163 | 5.913 | 5.914 | 3.3e-5 | 3,1,2 | 0.076 | 5.67 | 19 |
| spot | PushT2dHard | 0 | no | 0.186 | 0.192 | 42.31 | 42.65 | 3.9e-3 | 6,1,3 | 0.113 | 6.52 | 329 |
| spot | PushT2dHard | 1 | no | 0.061 | 0.059 | 26.05 | 26.05 | 8e-9 | 6,1 | 0.044 | 5.43 | 197 |
| spot | PushT2dHard | 2 | no | 0.032 | 0.030 | 16.61 | 16.61 | 8e-9 | 4 | 0.013 | 4.74 | 184 |
| spot_dt02 | PushBox2d | 0 | no | 0.135 | 0.135 | 4.925 | 4.925 | 1e-8 | 1,2 | 0.019 | 8.76 | 38 |
| spot_dt02 | PushBox2d | 1 | no | 0.207 | 0.207 | 6.098 | 6.263 | 1.2e-2 | many switches | 0.061 | 15.6 | 49 |
| spot_dt02 | PushBox2d | 2 | no | 0.061 | 0.156 | 3.248 | 3.248 | 1e-5 | many switches | 0.016 | 20.0 | 40 |

*Plan goal = 5|s_N|² + Q_yaw·θ_N² of the refined SPOT plan in SPOT's own model, without velocity terms.

**0/6 solved with the paper config (0/3 for the dt 0.2 variant).** What the rows show:
- **The relaxation works as advertised.** Gaps are 1e-8 to 4e-3, so the refined plans are certified near-globally
  optimal for SPOT's POP.
- **The tracker reproduces the plans.** Pusher tracking RMS is 1–2 mm. On the T, the final r is close to the plan
  goal; the box lands above its plan goal because of the horizon truncation in deviation 4.
- **The failure comes before the transfer.** The globally optimal plan of SPOT's objective does not reach our success
  tolerance even in SPOT's own model (plan goal 0.013–0.21 against 0.01). Their objective is a sum of running state
  costs plus a soft terminal penalty (×10) plus a force penalty over a 3 s horizon. The force bound (slider ≤ 0.17 m/s)
  and the force penalty make it trade terminal accuracy for effort.
- On the box, the approach and face-switch transits outside the plan also push the schedule past the 4 s horizon.
  A longer plan (dt 0.2) brings the plan goal down to 0.016–0.06 but has more face switches, so the schedule runs
  9–20 s and is cut off even harder.
- Closest: PushT2dHard s2 (r 0.032, a single face-4 push that rotates and translates) and s1 (r 0.061).
- I did not tune further. The only levers left are the objective weights (final_penalty, F_coeff) or a free-pusher
  mode with travel time, which would mean changing their formulation. Neither is allowed under the fidelity rule
  without your decision.

## Timing (login node, 16 cores, MOSEK 8 threads, shared load)
- PushBox2d: POP build 0.2 s, MOSEK 14–25 s, extraction 2.4 s, IPOPT ×3 1–7 s, transfer 7 s on the first seed
  (TrueLaw jit) and under 0.1 s after that. About 20–35 s per seed.
- PushT2dHard: MOSEK 173–308 s (the shared load varies), extraction 9 s, IPOPT 1–3 s. About 3–5.5 min per seed.
- **Memory: MOSEK on the T peaks at 11.4–15.1 GB RSS** (the official example uses 11.4 GB). This is above the ~8 GB
  guideline. 8 threads did not reduce it noticeably. The box uses 1.8 GB.

## What a full run takes
- PushBox2d gate seeds (6): about 3–4 min on CPU.
- PushT2dHard 30 seeds: about 30 × 4 min ≈ 2 h serial, at 11–15 GB per process. Run it on a CPU compute node with
  ≥ 32 GB per process, or 2–3 parallel processes on a 24-core node (≈ 45 min). The login node is not suitable because
  of the RSS limit.
- Command: `run_baseline.py --method spot --task PushT2dHard --seeds 0:30 --label spot --out results/spot.jsonl`
  (it resumes, skipping finished seeds).
