#!/bin/bash
# waits for the s40-79 roots, then rounding + P0
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
until [ $(grep -c ROW logs/plY_N15_d03.log 2>/dev/null) -ge 40 ]; do sleep 30; done
while pgrep -f "[c]pu_q2.sh" >/dev/null; do sleep 30; done
bash scripts/e2_round.sh pinch_lift 15 40-79 results/e2/plY_N15_d03 results/e2/rrY_N15_d03 --K 16 --kw '{"dmax": 0.03, "yaw": true}'
bash scripts/e3_p0Y.sh rrY_N15_d03 R2P0Y
