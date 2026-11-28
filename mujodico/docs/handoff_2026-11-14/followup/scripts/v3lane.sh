#!/bin/bash
# usage: v2lane.sh <logname> "Task seeds" ...   (runs wvcp v2 config sequentially)
SP=/tmp/claude-1000/-home-gchou-PycharmProjects-mujodico-main-dev-mujodico/9ca7e4b3-49a1-4858-9257-9f68499176c4/scratchpad
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
L=$1; shift
for ts in "$@"; do
  set -- $ts
  .venv/bin/python $SP/wvcp.py $1 $2 V3 $SP/runs/V3/V2.jsonl --lazy --early --overlap 1 --save $SP/runs/V3 $EXTRA >> $SP/runs/V3/log_$L.txt 2>&1 < /dev/null
done
