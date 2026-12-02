#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
until [ $(ls results/e2/algr_s*.json 2>/dev/null | wc -l) -ge 20 ]; do sleep 20; done
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
for ilc in 0 3; do for r in 0 1 2 3; do ch=$(seq -s, $r 4 19)
  .venv/bin/python $P/scripts/xfer_allegro.py --plans "$P/results/e2/algr_s{seed}_plans.npz" --seeds $ch --ilc $ilc --label AP0i$ilc \
     --out $P/results/e6/p0.jsonl --save-us $P/results/e6/us > $P/logs/e6_p0i${ilc}_$r.log 2>&1 &
done; done; wait
