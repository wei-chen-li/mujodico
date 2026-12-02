#!/bin/bash
# priority arms on the extra slice (geo_c3); the other queues skip arms already taken
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
D=scripts/geo/prior_swap.sh; export PAR=3 W=4
bash $D sa1d_A results/geo/sa1d_A 0-19 A
bash $D sa1i_A results/geo/sa1i_A 0-19 A
bash $D sa1m_A results/geo/sa1m_A 0-19 A
bash $D sa1d_Y results/geo/sa1d_Y 40-79 Y
bash $D supp_A results/geo/e0b_supp 0-19 A
bash $D sa1id_A results/geo/sa1id_A 0-19 A
bash $D sa1id_Y results/geo/sa1id_Y 40-79 Y
