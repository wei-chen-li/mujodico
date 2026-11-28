#!/bin/bash
# usage: sbatch -p ice-cpu -c 1 ... dispatch_pull.sh <queue> <alloc>:<P> [<alloc>:<P> ...] -- one 1-core batch job feeds several
# allocations from one shared pull queue (2026-11-27, nx)
for v in $(env | grep -o "^SLURM_[A-Z_]*" | grep -v "^SLURM_CONF$"); do unset $v; done
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech
Q=$1; shift
for ap in "$@"; do A=${ap%%:*}; P=${ap##*:}
  srun -n1 -N1 --jobid=$A --overlap bash $D/scripts/pull_worker.sh $Q $P &
  sleep 2
done
wait
