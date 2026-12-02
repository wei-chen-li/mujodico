#!/bin/bash
# launch q_pri.sh on geo_c3 when the allocation starts
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
until squeue -j 7466059 -h -o %T | grep -q RUNNING; do sleep 30; done
srun --jobid=7466059 --overlap -n1 -N1 bash $P/scripts/geo/q_pri.sh > $P/logs/geo/q_pri.out 2>&1
