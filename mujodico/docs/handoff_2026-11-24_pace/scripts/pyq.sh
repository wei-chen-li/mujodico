#!/bin/bash
# usage: pyq.sh <jobid> <jobfile> <parallel>  -- each line = python args (run in this folder, CPU jax); stdout -> logfile
JOB=$1; JF=$(readlink -f $2); P=${3:-3}
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
S=$D/mujodico/docs/handoff_2026-11-24_pace/scripts
LOG=$D/mujodico/docs/handoff_2026-11-24_pace/results/closure/logs; mkdir -p $LOG
N=$(basename $JF .txt)
srun --jobid=$JOB --overlap bash -c "source $D/pace_env.sh; export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'; cd $S; grep -v '^#' $JF | xargs -P $P -I{} bash -c 'echo [\$(date +%T)] start {}; bash $S/py1.sh {}; echo [\$(date +%T)] end {}' > $LOG/$N.log 2>&1"
