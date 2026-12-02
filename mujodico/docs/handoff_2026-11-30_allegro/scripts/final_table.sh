#!/bin/bash
# final summary: coarse solves + POSE-robust (dt/2) per arm  -> results/final_table.txt
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
POS_ONLY=1 JAX_PLATFORMS=cpu .venv/bin/python mujodico/docs/handoff_2026-11-30_allegro/scripts/robust_table.py "$@" 2>&1 | grep -v -i warn
