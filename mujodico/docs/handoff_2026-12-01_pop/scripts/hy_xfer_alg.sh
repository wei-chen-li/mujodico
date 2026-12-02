#!/bin/bash
# usage: hy_xfer_alg.sh <task> <plan prefix> <label>   (waits for the 20 plan files)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
until [ $(ls $P/results/e2/$2_s*_plans.npz 2>/dev/null | wc -l) -ge 20 ] && [ $(ls $P/results/e2/$2_s*.json 2>/dev/null | wc -l) -ge 20 ]; do sleep 30; done
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
for r in 0 1 2 3 4 5; do ch=$(seq -s, $r 6 19)
  .venv/bin/python $P/scripts/xfer_allegro.py --task $1 --plans "$P/results/e2/$2_s{seed}_plans.npz" --seeds $ch --top 4 --arrival 4 --ilc 2 \
     --label $3 --out $P/results/e6/p0.jsonl --save-us $P/results/e6/us > $P/logs/p0_$3_$r.log 2>&1 &
done; wait
