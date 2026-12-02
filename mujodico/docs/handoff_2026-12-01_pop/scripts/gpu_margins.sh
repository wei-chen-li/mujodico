#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
bash scripts/gpu_mroot.sh pinch_lift 15 0-19 results/e2/plm_N15_d02 --kw '{"dmax": 0.02}' > logs/plm_N15_d02.log 2>&1
for m in 0.0 0.6; do bash scripts/gpu_mroot.sh pinch_lift 15 0-19 results/e2/plm_N15_d03m$m --kw "{\"dmax\": 0.03, \"margin\": $m}" > logs/plm_N15_d03m$m.log 2>&1; done
