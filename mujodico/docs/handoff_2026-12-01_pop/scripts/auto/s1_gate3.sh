#!/bin/bash
# S1 gate rerun with the final code (export cache + prewarm), labels S1G2_*; after s1_gate2.sh.
P=mujodico/docs/handoff_2026-12-01_pop; cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
until grep -q "BENCH_DONE S1N_ILV3" $P/logs/auto/bench/done.log; do sleep 30; done
export OBJPATH_COST=length ABS_RBOUND=0
AUTO_INTERLEAVE=0 $P/scripts/auto/s1_bench.sh S1G2_W4E AllegroPenBoardLift20 0 1 2 3 4 5 6 7
$P/scripts/auto/s1_bench.sh S1G2_ILV3 AllegroScrewdriverLift20H 0 1 2 3 4 5 6 7
$P/scripts/auto/s1_bench.sh S1G2_ILV3 GripperCubeLift 40 41 42 43 44 45 46 47
