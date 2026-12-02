#!/bin/bash
# after the feed-forward fix: pen and cube, with and without the refinement (whole-grasp sampler, pacing off, top 2)
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 AUTO_PACE=0 AUTO_ALIGN=0
P=mujodico/docs/handoff_2026-12-01_pop; REF=$1; LP=$2; LC=$3; shift 3
for s in 0 1 2 3 4 5 6 7; do AUTO_REFINE=$REF .venv/bin/python $P/scripts/auto/plan.py AllegroPenBoardLift20:$s --cand 32 --top 2 --label $LP > $P/logs/auto/${LP}_$s.log 2>&1 & done
for s in 40 41 42 43 44 45 46 47; do AUTO_REFINE=$REF .venv/bin/python $P/scripts/auto/plan.py GripperCubeLift:$s --cand 32 --top 2 --label $LC > $P/logs/auto/${LC}_$s.log 2>&1 & done
wait
