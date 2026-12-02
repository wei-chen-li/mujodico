#!/bin/bash
# E1 v2 tail: wait for all v2 plans, XFER (body frame) on 30 seeds, wait for the v1 polish chain, then v2 P2, v2 P1, clean V14.
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd $P
until [ $(ls results/e1/rnd2m/*.json 2>/dev/null | wc -l) -ge 30 ]; do sleep 20; done
echo "xfer start $(date +%T)"
( source ../../../pace_env.sh; JAX_PLATFORMS=cpu ../../../.venv/bin/python scripts/xfer_pusht.py --seeds 0:30 --frame body \
    --rnd results/e1/rnd2m/N28_s{seed}_plans.npz --out results/e1/xfer_v2 > logs/e1/xfer_v2.log 2>&1 )
for s in $(seq 0 29); do [ -f results/e1/xfer_v2/us_$s.npz ] || ../../../.venv/bin/python -c "import numpy as np; np.savez('results/e1/xfer_v2/us_$s.npz', us=np.zeros((140,2)))"; done
echo "xfer end $(date +%T)"
until grep -q "== P1 end" logs/e1/polish_v1.log; do sleep 20; done
bash scripts/e1_polish.sh xfer_v2 v2 P2 P1
bash scripts/e1_polish.sh none clean BASE
