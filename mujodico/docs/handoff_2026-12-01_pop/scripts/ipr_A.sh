#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop; cd $P
JAX_PLATFORMS=cpu /usr/bin/time -v /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/.venv/bin/python scripts/pop_round_ippas.py --model pinch_lift --N 15 --seeds 0-19 \
  --kw '{"dmax":0.03,"pad_dz":0.02}' --traj 'results/e2/ts_A_s{seed}_round.npz' --K 32 --top 8 --max-iter 400 --repeat 1 --chunk 80 --out results/e2/ipr_A 2>&1 | grep -E "RESULT|chunks|Elapsed|Maximum res|rror"
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
for ch in 0,4,8,12,16 1,5,9,13,17 2,6,10,14,18 3,7,11,15,19; do
  .venv/bin/python $P/scripts/xfer_grip.py --plans "$P/results/e2/ipr_A_s{seed}_plans.npz" --seeds $ch --law honest --label IPRA --top 8 --out $P/results/e3/p0.jsonl > $P/logs/p0_IPRA_${ch%%,*}.log 2>&1 &
done; wait
