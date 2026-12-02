#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu
for r in 0 1 2 3; do ch=$(seq -s, $((40+r)) 4 79)
  .venv/bin/python $P/scripts/geo/handoff_perplan.py --plans "$P/results/geo/rnd_auto_Y_s{seed}_plans.npz" --seeds $ch --out $P/results/geo/perplan_Y.jsonl > $P/logs/geo/perplan_$r.log 2>&1 &
done; wait; echo "PERPLAN_DONE" >> $P/logs/geo/prior_swap_times.log
