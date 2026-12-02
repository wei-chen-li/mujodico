#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
D=scripts/geo/prior_swap.sh
bash $D auto_A results/e2/ts_A 0-19 A
bash $D raw_A results/geo/e0b_raw 0-19 A
bash $D uni_A results/e2/ts_A 0-19 A --prior uniform
bash $D auto_Y results/e2/ts_Y 40-79 Y
bash $D lpg01_Y results/geo/lpg01_Y 40-79 Y
