#!/bin/bash
# S1: run auto_e2e_alpas.py on TASK SEED... on this (GPU) node; the first seed runs alone until its first ALPAS batch
# is done (fills the node-local persistent XLA cache), then the rest in parallel.  usage: s1_bench.sh LABEL TASK SEED...
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
P=mujodico/docs/handoff_2026-12-01_pop; L=$1; TK=$2; shift 2; mkdir -p $P/logs/auto/bench
first=1
for s in "$@"; do
  LOG=$P/logs/auto/bench/${L}_${TK}_$s.log
  .venv/bin/python $P/scripts/auto/auto_e2e_alpas.py $TK:$s --label $L --cand ${CAND:-256} --try ${TRY:-4} --top ${TOP:-2} > $LOG 2>&1 &
  if [ $first = 1 ]; then first=0; for i in $(seq 120); do grep -q "S1 prewarm\|ALPAS batch\|Traceback" $LOG && break; sleep 5; done; fi
done; wait
echo "BENCH_DONE $L $TK $*" >> $P/logs/auto/bench/done.log
