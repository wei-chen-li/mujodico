#!/bin/bash
# $1 = seed range a-b; rounding (markov K32 top8) then P0 top 8 on GripperCubeLift
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
PAR=3 W=4 bash scripts/e2_round.sh pinch_lift 15 $1 results/e2/plY_N15_d03 results/e2/mkY32_N15_d03 --K 32 --top 8 --sampler markov --kw '{"dmax": 0.03, "yaw": true}'
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
a=${1%-*}; b=${1#*-}
for r in 0 1 2 3; do ch=$(seq -s, $((a+r)) 4 $b)
  .venv/bin/python $P/scripts/xfer_grip.py --task GripperCubeLift --plans "$P/results/e2/mkY32_N15_d03_s{seed}_plans.npz" --seeds $ch --law honest --label MKY32P0 \
     --top 8 --out $P/results/e3/p0.jsonl --save-us $P/results/e3/us > $P/logs/p0_MKY32P0_${a}_$r.log 2>&1 &
done; wait
