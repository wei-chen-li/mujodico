#!/bin/bash
# S1: warm the node's ALPAS caches with one run, then hybrid S1H3 (ALPAS on the GPU), then optionally ipopt S1J2.
P=mujodico/docs/handoff_2026-12-01_pop; cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
WARM=$1; J=$2; shift 2
source pace_env.sh >/dev/null 2>&1
OMP_NUM_THREADS=1 AUTO_SOLVER=hybrid ABS_EXPAND=1 AUTO_WORKERS=2 JAX_PLATFORMS=cuda,cpu .venv/bin/python $P/scripts/auto/auto_e2e.py $WARM --label S1WARM --cand 256 --try 4 --top 2 > $P/logs/auto/s1/warm_$(hostname).log 2>&1
SOLVER=hybrid $P/scripts/auto/s1_gate4.sh S1H3 "$@"
[ "$J" = 1 ] && SOLVER=ipopt $P/scripts/auto/s1_gate4.sh S1J2 "$@"
