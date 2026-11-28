#!/bin/bash
# usage: cpulane.sh <cpus> <out.jsonl> [wrapper.py] < spec   (IP-PAS harness on CPU; INIT env passed through)
SP=$(dirname $(readlink -f $0)); C=$1; OUT=$(readlink -f "$2"); XP=${3:-/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts/xp.py}
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu IPPAS_JAX_CACHE=$SP/jaxcache_cpu IPPAS_EXPORT=
while IFS='|' read -r T R L J I; do
  [ -z "$T" ] && continue
  taskset -c $C .venv/bin/python $XP "$T" "$R" "$L" "$J" "$I" "$OUT" > $SP/runs/cpulog_${L}_${T}.txt 2>&1 < /dev/null || echo "FAIL $T $L cpu" >> $SP/runs/fail.txt
done
