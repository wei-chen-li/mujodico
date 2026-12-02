#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P

for m in 0.0 0.6; do
  bash scripts/e2_round.sh pinch_lift 15 0-19 results/e2/plm_N15_d03m$m results/e2/rr2_N15_d03m$m --K 16 --kw "{\"dmax\": 0.03, \"margin\": $m}"
  bash scripts/e3_p0.sh rr2_N15_d03m$m R2P0d03m$m
done
