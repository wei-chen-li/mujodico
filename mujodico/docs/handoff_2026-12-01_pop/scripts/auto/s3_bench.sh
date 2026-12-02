#!/bin/bash
# S3: chain pipeline through auto_e2e.py (dispatch hook) on TASK:SEED items, P in parallel. usage: s3_bench.sh LABEL P ITEM...
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
P=mujodico/docs/handoff_2026-12-01_pop; L=$1; NP=$2; shift 2; mkdir -p $P/logs/auto/s3
printf '%s\n' "$@" | xargs -P $NP -I{} sh -c ".venv/bin/python $P/scripts/auto/auto_e2e.py {} --label $L > $P/logs/auto/s3/${L}_\$(echo {} | tr : _).log 2>&1"
echo "S3BENCH_DONE $L $*" >> $P/logs/auto/bench/done.log
