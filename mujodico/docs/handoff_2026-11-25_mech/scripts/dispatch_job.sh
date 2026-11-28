#!/bin/bash
# usage: sbatch ... dispatch_job.sh <alloc jobid> <jobfile> -- runs remote.sh from a tiny batch job, so the job steps do not
# depend on an interactive node (2026-11-26: the interactive allocation was OOM-killed and took its srun clients with it)
for v in $(env | grep -o "^SLURM_[A-Z_]*" | grep -v "^SLURM_CONF$"); do unset $v; done   # the batch job's SLURM_* env made srun start one copy per CPU
bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/remote.sh "$1" "$2"
