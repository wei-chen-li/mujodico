#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop
for sq in 0.004 0.006; do for r in 0 1 2 3 4 5; do ch=$(seq -s, $((40+r)) 6 79)
  .venv/bin/python $P/scripts/xfer_grip.py --task GripperCubeLift --plans "$P/results/e2/rrY_N15_d03_s{seed}_plans.npz" --seeds $ch --law honest \
     --label R2P0Ysq$sq --sq-extra $sq --out $P/results/e3/p0.jsonl --save-us $P/results/e3/us > $P/logs/p0_R2P0Ysq${sq}_$r.log 2>&1 &
done; done; wait
