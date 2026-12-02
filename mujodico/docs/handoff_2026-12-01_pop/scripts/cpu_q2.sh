#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
bash scripts/e2_round.sh pinch_lift 15 0-19 results/e2/plm_N15_d02 results/e2/rr2_N15_d02 --K 16 --kw '{"dmax": 0.02}'
bash scripts/e3_p0.sh rr2_N15_d02 R2P0d02
bash scripts/e2_round.sh pinch_tilt 15 0-19 results/e2/ptm_N15 results/e2/rt_N15 --K 16
