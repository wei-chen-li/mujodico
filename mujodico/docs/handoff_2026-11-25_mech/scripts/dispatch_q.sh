#!/bin/bash
# usage: sbatch ... dispatch_q.sh <alloc jobid> <jobfile> [P] -- remote_q.sh from a 1-core batch job
bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/remote_q.sh "$1" "$2" "${3:-8}"
