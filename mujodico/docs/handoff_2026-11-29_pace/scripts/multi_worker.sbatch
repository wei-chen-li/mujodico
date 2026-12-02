#!/bin/bash
# 2026-11-29 consolidated worker: N tasks x 6 cores, placed by Slurm on any nodes with free cores (fragmented OK); one solver slot per
# task (cgroup-confined to its 6 cores, so XLA thread pools match), all pulling from one queue.  One job counts once against the
# per-user submit limit.
#SBATCH -A gtisc -p ice-cpu -q coe-ice --ntasks=16 --cpus-per-task=6 --mem-per-cpu=4500M -t 8:00:00 -J p29_m
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/results/cpu/multi_%j.out
unset SLURM_CPU_BIND
srun --ntasks=$SLURM_NTASKS --cpus-per-task=6 --cpu-bind=cores --kill-on-bad-exit=0 bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/scripts/qworker_task.sh /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/results/cpu/queue4.txt 1
