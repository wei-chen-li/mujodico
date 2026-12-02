#!/bin/bash
# run auto_e2e.py on a list of task:seed in parallel on this node. usage: bench.sh LABEL TASK SEED...
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
P=mujodico/docs/handoff_2026-12-01_pop; L=$1; TK=$2; shift 2; mkdir -p $P/logs/auto/bench
for s in "$@"; do .venv/bin/python $P/scripts/auto/auto_e2e.py $TK:$s --label $L --cand ${CAND:-256} --try ${TRY:-4} --top ${TOP:-2} > $P/logs/auto/bench/${L}_${TK}_$s.log 2>&1 & done; wait
echo "BENCH_DONE $L $TK $*" >> $P/logs/auto/bench/done.log
