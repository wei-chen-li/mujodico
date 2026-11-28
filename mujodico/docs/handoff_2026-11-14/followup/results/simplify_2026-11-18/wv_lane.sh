#!/bin/bash
# WVCP S2 ablations, run solo one after another
SP=$(dirname $(readlink -f $0)); OUT=$SP/runs/wv/abl.jsonl
WV=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts/wvcp.py
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
S2="--lazy --early --overlap 1 --ov-fallback --commit-final --inner all --stop-tol 0.001 --warm --inner-every 10 --iters-scale 0.5 --cap-escalate"
run() { L=$1; shift; for ts in "PushSquareKnobTable 0:10" "FingersSphere2dRandomizedHardLong 0:24"; do set -- $ts "$@"; T=$1; S=$2; shift 2
  .venv/bin/python $WV $T $S $L $OUT $S2 "$@" >> $SP/runs/wv/log_$L.txt 2>&1 < /dev/null || echo "FAIL $T $L" >> $SP/runs/wv/fail.txt; done; }
run base_r1
run one_r1 --starts one
run nomargin_r1 --margin 0
run one_r2 --starts one
run nomargin_r2 --margin 0
echo DONE > $SP/runs/wv/done
