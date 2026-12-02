#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop
for ld in 0.05 0.1; do for ch in 0,2,4,6,8,10,12,14,16,18 1,3,5,7,9,11,13,15,17,19; do
  .venv/bin/python $P/scripts/xfer_grip.py --plans "$P/results/e2/rr2_N15_s{seed}_plans.npz" --seeds $ch --law honest --label R2P0L$ld \
     --lead $ld --out $P/results/e3/p0.jsonl --save-us $P/results/e3/us > $P/logs/p0_lead${ld}_${ch%%,*}.log 2>&1 &
done; done; wait
