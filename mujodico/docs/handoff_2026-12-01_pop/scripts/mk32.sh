#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
PAR=2 W=4 bash scripts/e2_round.sh pinch_lift 15 0-19 results/e2/plm_N15_d03 results/e2/mk32_N15_d03 --K 32 --top 8 --sampler markov --kw '{"dmax": 0.03}'
bash scripts/e3_p0.sh mk32_N15_d03 MK32P0 --top 8
