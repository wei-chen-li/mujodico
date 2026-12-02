#!/bin/bash
# usage: qworker.sh <queue file> <P> -- P slots; each pops the first line (flock) and runs it with bash -c, until the queue is empty.
# Lines are shell commands.  Started / finished lines are appended to <queue>.started / .done (time, host, job id).
Q=$1; P=${2:-6}
slot() {
  while true; do
    line=$(flock "$Q.lock" bash -c 'l=$(grep -m1 -v "^\s*$" "$0"); if [ -n "$l" ]; then grep -v -x -F -- "$l" "$0" > "$0.tmp"; mv "$0.tmp" "$0"; fi; echo "$l"' "$Q")
    [ -z "$line" ] && break
    echo "$(date +%m-%d_%H:%M) $(hostname -s) $SLURM_JOB_ID.$SLURM_PROCID $line" >> "$Q.started"
    bash -c "$line"; rc=$?
    echo "$(date +%m-%d_%H:%M) $(hostname -s) $SLURM_JOB_ID.$SLURM_PROCID rc=$rc $line" >> "$Q.done"
  done
}
sleep $(( ${SLURM_PROCID:-0} * 15 )); for i in $(seq $P); do slot & sleep 20; done
wait
