#!/bin/bash
# usage: remote.sh <jobid> <jobfile>   -- each line: [ENV=VAL ...] <Task> <a:b> <label> <out.jsonl> [flags]; all lines run concurrently on the allocation
JOB=$1; JF=$2
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech
n=$(grep -cv '^\s*$' $JF)
srun -n1 -N1 --jobid=$JOB --overlap bash -c "grep -v '^\s*\$' $JF | xargs -P $n -I{} bash -c 'envs=(); set -- {}; while [[ \"\$1\" == *=* ]]; do envs+=(\"\$1\"); shift; done; env \"\${envs[@]}\" bash $D/scripts/run_dump.sh \"\$@\"'"
