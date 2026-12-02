#!/bin/bash
# E3 roots lost to the quota: auto cover, free cells / merged, faces x2 x4 x8 (5 pilot seeds, 30 min cap each)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
for X in cells:2 merged:4 cells:4 merged:8 cells:8; do FR=${X%:*}; SD=${X#*:}; TAG=e3_${FR}_auto_d$SD
  /usr/bin/time -v timeout 1800 $PY scripts/geo/mroot_geo.py --model gen_pinch --N 15 --seeds 0-4 --cover auto \
     --kw "{\"dmax\": 0.03, \"pad_dz\": 0.02, \"free\": \"$FR\", \"subdiv\": $SD}" --out results/geo/$TAG > logs/geo/$TAG.log 2>&1
  echo "E3ROOT_DONE $TAG" >> logs/geo/prior_swap_times.log
done
