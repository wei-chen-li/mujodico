#!/bin/bash
# CPU-only slots (no GPU-minute cap): N tasks x 8 cores, one solver per task, same queue as the GPU workers.
#SBATCH -A gtisc -p pace-cpu -q pace-grade --ntasks=1 --cpus-per-task=8 --mem-per-cpu=4500M -t 8:00:00 -J tools_g
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_tools/results/gpu/cpu_multi_%j.out
unset SLURM_CPU_BIND
export JAX_PLATFORMS=cpu
srun --ntasks=$SLURM_NTASKS --cpus-per-task=8 --cpu-bind=cores --kill-on-bad-exit=0 bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/scripts/qworker_task.sh /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_tools/results/gpu/queue.txt 1
