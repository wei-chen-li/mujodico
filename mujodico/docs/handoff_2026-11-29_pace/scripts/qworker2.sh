#!/bin/bash
# usage: qworker2.sh <queue file> <P> -- as qworker.sh, but each of the P slots is pinned (taskset) to its own 1/P of the job's
# CPUs, so JAX/XLA thread pools (sized from the affinity mask) do not oversubscribe the allocation.
Q=$1; P=${2:-2}
CPUS=($(python3 -c 'import os; print(" ".join(map(str, sorted(os.sched_getaffinity(0)))))')); n=$(( ${#CPUS[@]} / P ))
slot() {
  local set=$(IFS=,; echo "${CPUS[*]:$(( $1 * n )):$n}")
  while true; do
    line=$(flock "$Q.lock" bash -c 'l=$(grep -m1 -v "^\s*$" "$0"); if [ -n "$l" ]; then grep -v -x -F -- "$l" "$0" > "$0.tmp"; mv "$0.tmp" "$0"; fi; echo "$l"' "$Q")
    [ -z "$line" ] && break
    echo "$(date +%m-%d_%H:%M) $(hostname -s) $SLURM_JOB_ID cpus=$set $line" >> "$Q.started"
    taskset -c $set bash -c "$line"; rc=$?
    echo "$(date +%m-%d_%H:%M) $(hostname -s) $SLURM_JOB_ID rc=$rc $line" >> "$Q.done"
  done
}
for i in $(seq 0 $((P - 1))); do slot $i & sleep 20; done
wait
