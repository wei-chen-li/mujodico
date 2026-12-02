#!/bin/bash
# E3 P0: transfer the top-4 rounded plans per seed, honest judge (+ dt/2 on the best); 4 parallel seed chunks
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop; PL=$1; LAB=$2; shift 2
for ch in 0,4,8,12,16 1,5,9,13,17 2,6,10,14,18 3,7,11,15,19; do
  .venv/bin/python $P/scripts/xfer_grip.py --plans "$P/results/e2/${PL}_s{seed}_plans.npz" --seeds $ch --law honest --label $LAB \
     --out $P/results/e3/p0.jsonl --save-us $P/results/e3/us "$@" > $P/logs/p0_${LAB}_${ch%%,*}.log 2>&1 &
done; wait
