#!/bin/bash
# one python job line: [ENV=VAL ...] script.py args  (run from the scripts folder)
envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
env "${envs[@]}" /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/.venv/bin/python "$@"
