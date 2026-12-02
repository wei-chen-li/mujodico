#!/bin/bash
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
# run auto_e2e.py on a list of task:seed in parallel on this node. usage: bench.sh LABEL TASK SEED...
cd "$repo" || exit 1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
P=mujodico/docs/handoff_2026-12-01_pop; L=$1; TK=$2; shift 2; mkdir -p $P/logs/auto/bench
pids=()
for s in "$@"; do
  .venv/bin/python "$P/scripts/auto/auto_e2e.py" "$TK:$s" --label "$L" --cand "${CAND:-256}" --try "${TRY:-4}" --top "${TOP:-2}" > "$P/logs/auto/bench/${L}_${TK}_$s.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=$?
done
[ "$status" -eq 0 ] || exit "$status"
echo "BENCH_DONE $L $TK $*" >> $P/logs/auto/bench/done.log
