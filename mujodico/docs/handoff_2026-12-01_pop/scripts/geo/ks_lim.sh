#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu
for r in 0 1 2 3; do ch=$(seq -s, $((40+r)) 4 79)
  .venv/bin/python $P/scripts/geo/kseed.py --task GripperCubeLift --plans "$P/results/geo/rnd_auto_Y_s{seed}_plans.npz" --seeds $ch --label KS4_auto_Y --lim 0.003 --out $P/results/geo/p0.jsonl > $P/logs/geo/ks4_$r.log 2>&1 &
  .venv/bin/python $P/scripts/geo/kseed.py --task GripperCubeLift --plans "$P/results/geo/rnd_auto_Y_s{seed}_plans.npz" --seeds $ch --label KS5_auto_Y --lim 0.003 --fix wrx,wry --out $P/results/geo/p0.jsonl > $P/logs/geo/ks5_$r.log 2>&1 &
done; wait
echo "P0_DONE KS4/KS5" >> $P/logs/geo/prior_swap_times.log
