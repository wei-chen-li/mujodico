#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
for K in 16 32; do PAR=1 W=6 bash scripts/e2_round.sh pinch_lift 15 0-19 results/e2/plm_N15_d03 results/e2/mk${K}_N15_d03 --K $K --sampler markov --kw '{"dmax": 0.03}'; done
