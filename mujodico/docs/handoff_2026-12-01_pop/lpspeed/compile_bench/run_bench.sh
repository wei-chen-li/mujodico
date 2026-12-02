#!/bin/bash
# run_bench.sh <module_dir> <tag> [extra env...]: cold + disk-warm for cube and bar
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
source pace_env.sh >/dev/null 2>&1; unset JAX_PLATFORMS
M=$1; TAG=$2; shift 2
for kv in "$@"; do export "$kv"; done
for task in cube bar; do
  C=/tmp/$USER/lpcomp_${TAG}_${task}_$$; rm -rf $C; mkdir -p $C
  export IPPAS_JAX_CACHE=$C/xla LP_IPM_EXE_CACHE=$C/exe
  echo "[$TAG cold]";  .venv/bin/python mujodico/docs/handoff_2026-12-01_pop/lpspeed/t_compile.py $M $task 16 2>&1 | grep -v Warning
  echo "[$TAG warm]";  .venv/bin/python mujodico/docs/handoff_2026-12-01_pop/lpspeed/t_compile.py $M $task 16 2>&1 | grep -v Warning
  rm -rf $C
done
