#!/bin/bash
# usage: launch.sh <jobid> <name> <command...> -- detached GPU step inside a running job (one process per arm)
J=$1; N=$2; shift 2
nohup setsid srun --jobid=$J --overlap -n1 -c3 --gres=gpu:1 bash -c "cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; $*" > /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/results/robust/logs/step_$N.out 2>&1 < /dev/null &
echo "$(date +%H:%M) launched $N in $J" >> /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/results/robust/launch.log
