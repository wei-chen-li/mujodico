#!/bin/bash
# after the E0-b roots: E0-c merged free mode root (gen_pinch free=merged, auto cover), Aligned s0-19 then CubeLift s40-79
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
while pgrep -f "[e]0b_roots.sh" >/dev/null; do sleep 20; done
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
$PY scripts/geo/mroot_geo.py --model gen_pinch --N 15 --seeds 0-19 --kw '{"dmax": 0.03, "pad_dz": 0.02, "free": "merged"}' --out results/geo/e0c_mrg_A > logs/geo/e0c_root_A.log 2>&1
$PY scripts/geo/mroot_geo.py --model gen_pinch --N 15 --seeds 40-79 --kw '{"dmax": 0.03, "pad_dz": 0.02, "free": "merged", "yaw": true}' --out results/geo/e0c_mrg_Y > logs/geo/e0c_root_Y.log 2>&1
