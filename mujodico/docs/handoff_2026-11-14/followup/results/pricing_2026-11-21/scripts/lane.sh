#!/bin/bash
# usage: lane.sh <out.jsonl> [wrapper.py] < spec    (spec lines "Task|a:b|label|json|iters")
SP=$(dirname $(readlink -f $0)); OUT=$(readlink -f "$1"); XP=${2:-/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts/xp.py}
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false INIT=hold
while IFS='|' read -r T R L J I; do
  [ -z "$T" ] && continue
  .venv/bin/python $XP "$T" "$R" "$L" "$J" "$I" "$OUT" > $SP/runs/log_${L}_${T}_$(basename $OUT .jsonl).txt 2>&1 < /dev/null || echo "FAIL $T $L $(basename $OUT)" >> $SP/runs/fail.txt
done
echo DONE >> $SP/runs/done_$(basename $OUT)
