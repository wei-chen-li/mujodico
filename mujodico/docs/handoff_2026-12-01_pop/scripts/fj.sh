#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop
for L in "$@"; do FJ_TC=1 HELD_K=0 .venv/bin/python mujodico/docs/handoff_2026-11-30_liftstack/scripts/finejudge_law.py $P/results/pol/plans 2 $L:GripperCubeLiftAligned:$(seq -s, 0 19) > $P/logs/fj_$L.log 2>&1 & done; wait
