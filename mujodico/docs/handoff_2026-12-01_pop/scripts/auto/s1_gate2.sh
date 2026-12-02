#!/bin/bash
# S1 follow-up after s1_gate.sh: ALPAS-only plans (S1_FT=none; IPOPT cold only where ALPAS pinf > 1e-3) on pen / screwdriver.
P=mujodico/docs/handoff_2026-12-01_pop; cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
until grep -q "BENCH_DONE S1G_W4E" $P/logs/auto/bench/done.log; do sleep 30; done
export OBJPATH_COST=length ABS_RBOUND=0 S1_FT=none
AUTO_INTERLEAVE=0 $P/scripts/auto/s1_bench.sh S1N_W4E AllegroPenBoardLift20 0 1 2 3 4 5 6 7
$P/scripts/auto/s1_bench.sh S1N_ILV3 AllegroScrewdriverLift20H 0 1 2 3 4 5 6 7
