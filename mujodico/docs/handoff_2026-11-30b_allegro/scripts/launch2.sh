#!/bin/bash
# usage: launch.sh <jobid> <name> <env assignments + fast.sh args...>
# runs "env <assignments> bash fast.sh <mode> <seeds> <label> tool_fast.sh [VAR=val...]" as a detached srun step inside the held
# allocation; console log -> results/gpu/launch_<name>.out
A=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30b_allegro
F=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts/fast.sh
J=$1; N=$2; shift 2
echo "$(date +%m-%d_%H:%M) job $J $N: $*" >> $A/results/gpu/launches.txt
setsid nohup srun --jobid=$J --overlap -n1 -N1 bash -c "cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; export RESDIR=$A/results/gpu; env $* " > $A/results/gpu/launch_$N.out 2>&1 < /dev/null &
