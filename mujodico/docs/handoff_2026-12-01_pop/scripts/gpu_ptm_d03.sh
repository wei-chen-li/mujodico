#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
while pgrep -f "[p]op_mroot.py --model pinch_tilt --N 15 --seeds 0-19 --out results/e2/ptm_N15 " >/dev/null; do sleep 20; done
bash scripts/gpu_mroot.sh pinch_tilt 15 0-19 results/e2/ptm_N15_d03 --kw '{"dmax": 0.03}' > logs/ptm_N15_d03.log 2>&1
