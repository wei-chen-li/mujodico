#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
P=mujodico/docs/handoff_2026-12-01_pop; LAB=$1; shift
for s in "$@"; do AUTO_PACE=${PACE:-1} AUTO_ALIGN=0 .venv/bin/python $P/scripts/auto/plan.py GripperCubeLift:$s --cand 32 --top ${TOP:-4} --label $LAB > $P/logs/auto/${LAB}_$s.log 2>&1 & done; wait
