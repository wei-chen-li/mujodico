#!/bin/bash
# usage: dev.sh <jobid> <python args...>   -- run a python script from this folder on allocation <jobid> (CPU jax)
JOB=$1; shift
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
srun --jobid=$JOB --overlap bash -c "source $D/pace_env.sh; export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false; cd $D/mujodico/docs/handoff_2026-11-24_pace/scripts; $D/.venv/bin/python $*" 2>&1 | grep -v -e '^---------' -e 'Slurm Prolog' -e '^Job ID' -e '^User ID' -e '^Account' -e '^Job name' -e '^Partition' -e '^QOS'
