#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
/usr/bin/time -v $PY scripts/geo/mroot_geo.py --model grip3d --N 12 --seeds 40-79 --cover supp --out results/geo/g3s_Y > logs/geo/g3s_Y.log 2>&1
