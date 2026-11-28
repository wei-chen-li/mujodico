#!/bin/bash
# one queue line: [ENV=VAL ...] <Task> <a:b> <label> <out.jsonl> [flags]  -> run_plfv.sh with those env vars
envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
B=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-23_bench/scripts
echo "[$(date +%T)] start $*"
env MEMFRAC=${MEMFRAC:-0.2} "${envs[@]}" bash $B/run_plfv.sh "$@"
echo "[$(date +%T)] end $*"
