#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop
for ch in 0,4,8,12,16 1,5,9,13,17 2,6,10,14,18 3,7,11,15,19; do
  .venv/bin/python $P/scripts/xfer_allegro.py --task AllegroScrewdriverLift20H --plans "$P/results/e2/sdr2_s{seed}_plans.npz" --seeds $ch --top 4 --arrival 4 --ilc 2 \
     --label SDARR --out $P/results/e6/p0.jsonl --save-us $P/results/e6/us > $P/logs/sdarr_${ch%%,*}.log 2>&1 &
done; wait
for ch in 0,4,8,12,16 1,5,9,13,17 2,6,10,14,18 3,7,11,15,19; do
  .venv/bin/python $P/scripts/xfer_allegro.py --task AllegroBBarLift20H --plans "$P/results/e2/algr_s{seed}_plans.npz" --seeds $ch --top 4 --arrival 4 --ilc 2 \
     --label BARARR --out $P/results/e6/p0.jsonl --save-us $P/results/e6/us > $P/logs/bararr_${ch%%,*}.log 2>&1 &
done; wait
