#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop
for law in base honest; do
  .venv/bin/python $P/scripts/xfer_grip.py --plans "$P/results/e3/wit_s{seed}.npz" --seeds 0,1,2,3,4,5 --law $law --label WIT$law --out $P/results/e3/p0_wit.jsonl --save-us $P/results/e3/us > $P/logs/p0_wit_$law.log 2>&1 &
done; wait
