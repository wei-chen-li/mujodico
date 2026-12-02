#!/bin/bash
# pen seeds 0-7, cached LPs: arm AUTO5 (force-aligned contacts) and AUTO6 (region-centre contacts), IK feasibility check on
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
P=mujodico/docs/handoff_2026-12-01_pop; LAB=$1; AL=$2; shift 2
for s in "$@"; do AUTO_PACE=${PACE:-1} AUTO_ALIGN=$AL .venv/bin/python $P/scripts/auto/plan.py AllegroPenBoardLift20:$s --cand 32 --top ${TOP:-4} --label $LAB > $P/logs/auto/${LAB}_$s.log 2>&1 & done; wait
