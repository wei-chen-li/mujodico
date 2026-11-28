#!/bin/bash
# lines "Task|a:b|variant|out|extra"
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
while IFS='|' read -r T R V O X; do
  [ -z "$T" ] && continue
  .venv/bin/python $H/scripts/e3_run.py $T $R $V $H/results/$O $X > $H/results/logs/e3_${V}_${T}_$(basename $O .jsonl).txt 2>&1 < /dev/null || echo "FAIL e3 $T $V" >> $H/results/logs/fail.txt
done
