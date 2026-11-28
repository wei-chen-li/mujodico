#!/bin/bash
# usage: t2lane.sh <cpus> < lines "Task seeds mode label [key=value...]"
SP=$(dirname $(readlink -f $0)); C=$1
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu IPPAS_JAX_CACHE=$SP/jaxcache_cpu IPPAS_EXPORT=
while read -r T S M L X; do
  [ -z "$T" ] && continue
  taskset -c $C .venv/bin/python $SP/priced.py $T $S $M $L $SP/runs/t2.jsonl $X > $SP/runs/t2log_${L}_${T}.txt 2>&1 < /dev/null || echo "FAIL $T $L" >> $SP/runs/fail.txt
done
echo "DONE lane $C" >> $SP/runs/done_t2.txt
