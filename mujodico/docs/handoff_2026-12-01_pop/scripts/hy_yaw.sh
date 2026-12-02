#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
bash scripts/hy_round.sh pinch_lift 15 40-79 '{"dmax":0.03,"pad_dz":0.02,"yaw":true}' 'results/e2/ts_Y_s{seed}_round.npz' results/e2/hy_Y
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
for r in 0 1 2 3 4 5 6 7; do ch=$(seq -s, $((40+r)) 8 79)
  .venv/bin/python $P/scripts/xfer_grip.py --task GripperCubeLift --plans "$P/results/e2/hy_Y_s{seed}_plans.npz" --seeds $ch --law honest --label HYY --top 8 --out $P/results/e3/p0.jsonl > $P/logs/p0_HYY_$r.log 2>&1 &
done; wait
