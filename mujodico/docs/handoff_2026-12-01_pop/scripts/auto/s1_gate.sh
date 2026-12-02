#!/bin/bash
# S1 gate: cube s40-47 (as ILV3), screwdriver s0-7 (as ILV3), pen s0-7 (as W4E: no interleaving); nominal paths as in
# those rows (OBJPATH_COST=length, ABS_RBOUND=0).  Runs on the S1 GPU node, one task at a time (8 cores).
P=mujodico/docs/handoff_2026-12-01_pop; cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export OBJPATH_COST=length ABS_RBOUND=0
$P/scripts/auto/s1_bench.sh S1G_ILV3 GripperCubeLift 40 41 42 43 44 45 46 47
$P/scripts/auto/s1_bench.sh S1G_ILV3 AllegroScrewdriverLift20H 0 1 2 3 4 5 6 7
AUTO_INTERLEAVE=0 $P/scripts/auto/s1_bench.sh S1G_W4E AllegroPenBoardLift20 0 1 2 3 4 5 6 7
