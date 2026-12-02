#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
D=scripts/geo/prior_swap.sh
bash $D sa1_A results/geo/sa1_A 0-19 A
bash $D lpg01_A results/geo/lpg01_A 0-19 A
bash $D lpg0_A results/geo/lpg0_A 0-19 A
bash $D lpnx_A results/geo/lpnx_A 0-19 A
bash $D sa1_Y results/geo/sa1_Y 40-79 Y
