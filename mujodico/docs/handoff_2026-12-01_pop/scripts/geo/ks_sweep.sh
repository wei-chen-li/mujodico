#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu
run(){ L=$1; shift; for r in 0 1 2 3; do ch=$(seq -s, $((40+r)) 4 79)
  .venv/bin/python $P/scripts/geo/kseed.py --task GripperCubeLift --plans "$P/results/geo/rnd_auto_Y_s{seed}_plans.npz" --seeds $ch --label $L "$@" --out $P/results/geo/p0.jsonl > $P/logs/geo/${L}_$r.log 2>&1 &
done; }
run KS6_noff --lim 0.003 --no-ff
run KS7_d3 --lim 0.003 --delta 0.003
run KS8_l1 --lim 0.001
wait
echo "P0_DONE KS6-8" >> $P/logs/geo/prior_swap_times.log
