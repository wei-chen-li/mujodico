#!/bin/bash
# sbatch wrapper: runs gateN.sh <label> with $EXTRA inside a GPU batch job (no dependence on an interactive node)
for v in $(env | grep -o "^SLURM_[A-Z_]*" | grep -v "^SLURM_CONF$\|^SLURM_JOB_ID$\|^SLURM_JOBID$\|^SLURM_STEP_GPUS$\|^SLURM_JOB_GPUS$"); do :; done
bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/gateN.sh "$1"
