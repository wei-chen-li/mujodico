#!/bin/bash
# usage: collect.sh <queue-name> <jobid> [<jobid> ...]  -- run check_queue.py on each allocation's node-local
# /tmp/$USER/pace_results/<queue-name>_<jobid> (or <queue-name>) and append the checked rows to results/closure/<queue-name>_checked.jsonl
Q=$1; shift
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
S=$D/mujodico/docs/handoff_2026-11-24_pace/scripts; OUT=$D/mujodico/docs/handoff_2026-11-24_pace/results/closure/${Q}_checked.jsonl
for J in "$@"; do
  srun --jobid=$J --overlap bash -c "source $D/pace_env.sh; export JAX_PLATFORMS=cpu; cd $S; for d in /tmp/\$USER/pace_results/${Q}_*; do [ -d \$d ] && $D/.venv/bin/python check_queue.py \$d > /dev/null 2>\$d/check_err.txt; cat \$d/checked.jsonl; done" 2>/dev/null | grep '^{' >> $OUT
done
wc -l $OUT
