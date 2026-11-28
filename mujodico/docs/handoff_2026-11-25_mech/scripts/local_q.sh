#!/bin/bash
# usage: local_q.sh <jobfile> [P]   -- as remote_q.sh but on the current node (no srun)
JF=$1; P=${2:-4}
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech
grep -v '^\s*$' $JF | xargs -P $P -I{} bash -c 'envs=(); set -- {}; while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done; env "${envs[@]}" bash '$D'/scripts/run_dump.sh "$@"'
