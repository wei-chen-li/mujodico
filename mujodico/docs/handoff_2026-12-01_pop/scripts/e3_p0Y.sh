#!/bin/bash
# P0 for GripperCubeLift s40-79 (rotated pinch plane), 4 chunks
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop; PL=$1; LAB=$2; shift 2
for r in 0 1 2 3; do ch=$(seq -s, $((40+r)) 4 79)
  .venv/bin/python $P/scripts/xfer_grip.py --task GripperCubeLift --plans "$P/results/e2/${PL}_s{seed}_plans.npz" --seeds $ch --law honest --label $LAB \
     --out $P/results/e3/p0.jsonl --save-us $P/results/e3/us "$@" > $P/logs/p0_${LAB}_$r.log 2>&1 &
done; wait
