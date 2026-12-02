#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop; cd $P; export XLA_PYTHON_CLIENT_PREALLOCATE=false
for MI in 100; do
  /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/.venv/bin/python -u scripts/pop_round_ippas.py --model pinch_lift --N 15 --seeds 0,1 \
    --kw '{"dmax":0.03,"pad_dz":0.02}' --traj 'results/e2/ts_A_s{seed}_round.npz' --K 16 --top 8 --max-iter $MI --repeat 1 --chunk 32 --out results/e2/iprp_A 2>&1 | grep -E "RESULT|chunks|rror"
done
