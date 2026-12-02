#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
PAR=1 W=5 bash scripts/e2_round.sh pinch_lift 15 0-19 results/e2/plm_N15_d03 results/e2/mku16_N15_d03 --K 16 --sampler markov --prior uniform --kw '{"dmax": 0.03}'
