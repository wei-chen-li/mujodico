#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
bash scripts/gpu_mroot.sh pinch_lift 15 40-79 results/e2/plY_N15_d03 --kw '{"dmax": 0.03, "yaw": true}' > logs/plY_N15_d03.log 2>&1
bash scripts/pol.sh $(seq -s, 40 79) LFJr GripperCubeLift > logs/pol_LFJr.log 2>&1
