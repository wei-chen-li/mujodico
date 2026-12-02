#!/bin/bash
# $@ = seed chunks (comma lists), one process each
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop
for ch in "$@"; do
  .venv/bin/python $P/scripts/xfer_allegro.py --plans "$P/results/e2/algr_s{seed}_plans.npz" --seeds $ch --top 4 --track 3 --ilc 2 --label AP0T3 \
     --out $P/results/e6/p0.jsonl --save-us $P/results/e6/us > $P/logs/e6_trk3_${ch%%,*}.log 2>&1 &
done; wait
