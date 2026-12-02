#!/bin/bash
# like bench.sh, but each seed is split over NSH processes (candidate shards), then merged. usage: bench_shard.sh LABEL TASK SEED...
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
P=mujodico/docs/handoff_2026-12-01_pop; L=$1; TK=$2; shift 2; N=${NSH:-4}; mkdir -p $P/logs/auto/bench
for s in "$@"; do
  ( for i in $(seq 0 $((N-1))); do .venv/bin/python $P/scripts/auto/auto_e2e.py $TK:$s --label $L --cand ${CAND:-256} --try ${TRY:-4} --top ${TOP:-2} --shard $i/$N > $P/logs/auto/bench/${L}_${TK}_${s}_sh$i.log 2>&1 & done; wait
    .venv/bin/python $P/scripts/auto/merge_shards.py $L $TK $s --try ${TRY:-4} --top ${TOP:-2} >> $P/logs/auto/bench/${L}_${TK}_${s}_merge.log 2>&1 ) &
done; wait
echo "BENCH_DONE $L $TK $* (sharded x$N)" >> $P/logs/auto/bench/done.log
