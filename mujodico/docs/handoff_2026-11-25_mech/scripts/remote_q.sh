#!/bin/bash
# usage: remote_q.sh <jobid> <jobfile> [P]   -- as remote.sh, but at most P lines at a time (queue), default 8
JOB=$1; JF=$2; P=${3:-8}
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech
for v in $(env | grep -o "^SLURM_[A-Z_]*" | grep -v "^SLURM_CONF$"); do unset $v; done
srun -n1 -N1 --jobid=$JOB --overlap bash -c "grep -v '^\s*\$' $JF | xargs -P $P -I{} bash -c 'envs=(); set -- {}; while [[ \"\$1\" == *=* ]]; do envs+=(\"\$1\"); shift; done; env \"\${envs[@]}\" bash $D/scripts/run_dump.sh \"\$@\"'"
