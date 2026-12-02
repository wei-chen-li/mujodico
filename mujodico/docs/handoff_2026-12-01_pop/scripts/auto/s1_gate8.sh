#!/bin/bash
# S1: screwdriver pair with the per-task rot_init gate (integrator 12:45): hybrid S1H4 then ipopt S1J4 on g11.
P=mujodico/docs/handoff_2026-12-01_pop; cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
until grep -q "BENCH_DONE S1H3 AllegroPenBoardLift20" $P/logs/auto/bench/done.log; do sleep 30; done
SOLVER=hybrid $P/scripts/auto/s1_gate4.sh S1H4 AllegroScrewdriverLift20H:0,1,2,3,4,5,6,7
SOLVER=ipopt $P/scripts/auto/s1_gate4.sh S1J4 AllegroScrewdriverLift20H:0,1,2,3,4,5,6,7
