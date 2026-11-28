#!/bin/bash
# sequential C1 runs: lines "Task|a:b|label|out|extra args"
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
while IFS='|' read -r T R L O X; do
  [ -z "$T" ] && continue
  SAVE_DIR=$H/results/plans/c1 .venv/bin/python $H/scripts/c1_accept.py $T $R $L $H/results/$O $X > $H/results/logs/${L}_${T}_$(basename $O .jsonl).txt 2>&1 < /dev/null || echo "FAIL $T $L" >> $H/results/logs/fail.txt
done
