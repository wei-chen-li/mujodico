#!/bin/bash
# when allocation $1 starts, add a pull worker on it
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
until squeue -j $1 -h -o %T | grep -q RUNNING; do sleep 30; squeue -j $1 -h >/dev/null 2>&1 || exit 0; done
PAR=3 srun --jobid=$1 --overlap -n1 -N1 bash $P/scripts/geo/pull_worker.sh $P/logs/geo/tasks_cpu.txt $2 > $P/logs/geo/w_$2.out 2>&1
