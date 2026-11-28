#!/bin/bash
# usage: pl_lane.sh <label> <out.jsonl> '<kwargs json>' Task seeds [Task seeds ...]
SP=$(dirname $(readlink -f $0)); L=$1; O=$2; K=$3; shift 3
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false VERB=1 SAVE_DIR=$SP/pl/plans
while [ $# -gt 0 ]; do
  T=$1; S=$2; shift 2
  .venv/bin/python mujodico/docs/handoff_2026-11-14/followup/scripts/pl_run.py $T $S $L $O "$K" > $SP/pl/log_${L}_${T}.txt 2>&1 < /dev/null || echo "FAIL $T $L" >> $SP/pl/fail.txt
done
echo "DONE $L $T" >> $SP/pl/done.txt
