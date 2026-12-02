#!/bin/bash
# S4: run auto_e2e_multi.py on TASK for SEEDS in parallel on this node. usage: s4_run.sh LABEL TASK SEED... (env: TRY, TOP, EXTRA)
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
P=mujodico/docs/handoff_2026-12-01_pop; L=$1; TK=$2; shift 2; mkdir -p $P/logs/auto/s4
for s in "$@"; do S4_DUMP=$P/results/auto/s4dump .venv/bin/python $P/scripts/auto/auto_e2e_multi.py $TK:$s --label $L --try ${TRY:-4} --top ${TOP:-2} $EXTRA > $P/logs/auto/s4/${L}_${TK}_$s.log 2>&1 & done; wait
echo "S4_DONE $L $TK $*" >> $P/logs/auto/s4/done.log
