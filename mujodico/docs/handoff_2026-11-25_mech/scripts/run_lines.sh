#!/bin/bash
# usage (inside a batch job): run_lines.sh <jobfile> -- each line: [ENV=VAL ...] <Task> <a:b> <label> <out.jsonl> [flags]; all lines
# run concurrently on THIS node via run_dump.sh (no srun; for GPU batch jobs)
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech
JF=$1; n=$(grep -cv '^\s*$' $JF)
grep -v '^\s*$' $JF | xargs -P $n -I{} bash -c 'envs=(); set -- {}; while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done; env "${envs[@]}" bash '$D'/scripts/run_dump.sh "$@"'
