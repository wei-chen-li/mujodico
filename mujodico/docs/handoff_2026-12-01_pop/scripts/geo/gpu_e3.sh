#!/bin/bash
# E3: growth with geometric detail (planar pinch, faces subdivided 1/2/4/8 -> 3/6/12/24 contact patches per pad)
# arms: free cells vs merged (A2) x cover auto vs supp (split cover stand-in for A3); 5 pilot seeds; 30 min timeout per run
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
while pgrep -f "[g]pu_q2.sh" >/dev/null; do sleep 20; done
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
# grip3d supp-cover probe (the auto cover OOMs at N 8 / 12 in the concurrent session's runs)
/usr/bin/time -v timeout 1800 $PY scripts/geo/mroot_geo.py --model grip3d --N 8 --seeds 40-41 --cover supp --out results/geo/e3_g3supp_N8 > logs/geo/e3_g3supp_N8.log 2>&1
for SD in 1 2 4 8; do for FR in merged cells; do for CV in supp auto; do
  TAG=e3_${FR}_${CV}_d$SD
  /usr/bin/time -v timeout 1800 $PY scripts/geo/mroot_geo.py --model gen_pinch --N 15 --seeds 0-4 --cover $CV \
     --kw "{\"dmax\": 0.03, \"pad_dz\": 0.02, \"free\": \"$FR\", \"subdiv\": $SD}" --out results/geo/$TAG > logs/geo/$TAG.log 2>&1
done; done; done
