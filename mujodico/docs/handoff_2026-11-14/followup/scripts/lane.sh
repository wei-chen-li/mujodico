#!/bin/bash
# usage: lane.sh <out.jsonl> < spec ; spec lines "Task|a:b|label|json|iters"
SP=$(dirname $(readlink -f $0))
OUT=$(readlink -f "$1")
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
while IFS='|' read -r T R L J I; do
  [ -z "$T" ] && continue
  .venv/bin/python $SP/xp.py "$T" "$R" "$L" "$J" "$I" "$OUT" > $SP/runs/log_${L}_${T}.txt 2>&1 || echo "FAIL $T $L" >> $SP/runs/fail.txt
done
