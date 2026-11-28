#!/bin/bash
# usage (on an allocation, via srun --overlap): pull_worker.sh <queue file> <P> -- 2026-11-27 (nx) shared pull queue: P slots, each
# pops the first line of the queue (flock) and runs it through run_dump.sh, until the queue is empty.  Lines: as remote.sh.
# Started lines -> <queue>.started (with host), finished -> <queue>.done.  Removing lines from the queue stops new starts.
Q=$1; P=${2:-4}
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech
slot() {
  while true; do
    line=$(flock "$Q.lock" bash -c 'l=$(grep -m1 -v "^\s*$" "$0"); if [ -n "$l" ]; then grep -v -x -F -- "$l" "$0" > "$0.tmp"; mv "$0.tmp" "$0"; fi; echo "$l"' "$Q")
    [ -z "$line" ] && break
    echo "$(date +%H:%M) $(hostname -s) $line" >> "$Q.started"
    envs=(); set -- $line; while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
    env "${envs[@]}" bash $D/scripts/run_dump.sh "$@"
    echo "$(date +%H:%M) $(hostname -s) $line" >> "$Q.done"
  done
}
for i in $(seq $P); do slot & sleep 3; done
wait
