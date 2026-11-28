#!/bin/bash
SP=$(dirname $(readlink -f $0)); OUT=$SP/runs/wv2/abl2.jsonl
WV=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts/wvcp.py
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
S2="--lazy --early --overlap 1 --ov-fallback --commit-final --inner all --stop-tol 0.001 --warm --inner-every 10 --iters-scale 0.5 --cap-escalate"
r() { T=$1; S=$2; L=$3; shift 3
  .venv/bin/python $WV $T $S $L $OUT $S2 "$@" >> $SP/runs/wv2/log_${L}_$T.txt 2>&1 < /dev/null || echo "FAIL $T $L" >> $SP/runs/wv2/fail.txt; }
for T in "PushBox2d 0:6" "AllegroBallTableHard 0:10" "AllegroCube 0:6"; do
  set -- $T
  r $1 $2 base_r1
  r $1 $2 one_r1 --starts one
  r $1 $2 one_r2 --starts one
done
r AllegroPen 0 base_r1
r AllegroPen 0 one_r1 --starts one
echo DONE > $SP/runs/wv2/done
