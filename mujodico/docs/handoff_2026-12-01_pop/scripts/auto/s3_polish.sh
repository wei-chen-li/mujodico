#!/bin/bash
# S3: backbone polish (V14 recipe, base law) from the chain pipeline's controls; copy of ../vplf_e1.sh (backbone's own
# class flags) writing to results/auto/s3pol. usage: s3_polish.sh <Task> <a:b> <polish label> <from label> [extra flags]
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
E=$P/results/auto/s3pol; mkdir -p $E/logs $E/plans
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
source pace_env.sh >/dev/null
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.3}; unset XLA_FLAGS
T=$1; R=$2; L=$3; F=$4; shift 4
V14=$(cat $H/results/vcycle/V14flags.txt)
BASE=${BASE:-"--warm pip --warm-ip 80 --lm 1 --mistrust 1 --dwell 10 --par-ls 1 --ro-every 2 --cycle 2"}
case $T in
  PushT2d*|PushBox2d) CLS="--mu0 1e-2 --ip-mu 0.1 --ip-mumin 0.1 --handoff-from true --restart true --lin-dev cpu";;
  PushSphere*) CLS="--mu0 1e-2 --lin-dev cpu --handoff-from incumbent";;
  *) CLS="--mu0 1e-3 --handoff-from incumbent";;
esac
FROM=""; [ "$F" != none ] && FROM="--from-us $P/results/auto/${F}_${T}_{seed}.npz"
SAVE_DIR=$E/plans .venv/bin/python $H/scripts/lfddp_v.py $T $R $L $E/s3pol.jsonl $BASE $CLS $V14 $FROM "$@" > $E/logs/log_${L}_${T}.txt 2>&1
echo "S3POL_DONE $L $T $R" >> $P/logs/auto/bench/done.log
