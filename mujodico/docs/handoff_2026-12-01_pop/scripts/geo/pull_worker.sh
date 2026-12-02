#!/bin/bash
# pull worker: pops the first line of a task list (flock) and runs it; exits when the list is empty.
# usage: pull_worker.sh LIST TAG
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
L=$1; W=$2
while true; do
  cmd=$(flock $L.lock -c "head -n1 $L; sed -i 1d $L")
  [ -z "$cmd" ] && break
  echo "$(date +%H:%M:%S) $W START $cmd" >> logs/geo/pull.log
  bash -c "$cmd"
  echo "$(date +%H:%M:%S) $W END $cmd" >> logs/geo/pull.log
done
