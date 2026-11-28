#!/bin/bash
# usage: lane.sh <out.jsonl> [wrapper.py] < spec    (spec lines "Task|a:b|label|json|iters")
# Runs xp.py (2026-11-14 followup harness) with INIT=hold; logs to results/logs, plans to $SAVE_DIR.
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
OUT=$(readlink -f "$1"); XP=${2:-$H/../handoff_2026-11-14/followup/scripts/xp.py}
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false INIT=hold
while IFS='|' read -r T R L J I; do
  [ -z "$T" ] && continue
  .venv/bin/python $XP "$T" "$R" "$L" "$J" "$I" "$OUT" > $H/results/logs/${L}_${T}_$(basename $OUT .jsonl).txt 2>&1 < /dev/null || echo "FAIL $T $L" >> $H/results/logs/fail.txt
done
