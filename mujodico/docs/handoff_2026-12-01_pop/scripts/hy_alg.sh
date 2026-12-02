#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
bash scripts/hy_round.sh pinch_allegro 15 0-19 '{}' 'results/e2/alg_s{seed}_round.npz' results/e2/hy_bar
bash scripts/hy_round.sh pinch_allegro 15 0-19 '{"obj":"sdriver"}' 'results/e2/sd2_s{seed}_round.npz' results/e2/hy_sd
