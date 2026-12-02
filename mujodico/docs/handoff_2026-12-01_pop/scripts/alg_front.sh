#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
bash scripts/gpu_mroot.sh pinch_allegro 15 0-19 results/e2/alg > logs/alg_root.log 2>&1
PAR=3 W=4 bash scripts/e2_round.sh pinch_allegro 15 0-19 results/e2/alg results/e2/algr --K 32 --top 8 --sampler markov
