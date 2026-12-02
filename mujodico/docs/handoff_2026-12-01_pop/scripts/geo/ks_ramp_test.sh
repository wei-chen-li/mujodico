#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
for r in 0 1 2 3; do ch=$(seq -s, $((40+r)) 4 79)
  .venv/bin/python mujodico/docs/handoff_2026-12-01_pop/scripts/geo/kseed.py --task GripperCubeLift --plans "mujodico/docs/handoff_2026-12-01_pop/results/geo/rnd_auto_Y_s{seed}_plans.npz" --seeds $ch --label KS3_auto_Y --pre ramp --out mujodico/docs/handoff_2026-12-01_pop/results/geo/p0.jsonl > mujodico/docs/handoff_2026-12-01_pop/logs/geo/ks_KS3_auto_Y_$r.log 2>&1 &
done; wait
echo "P0_DONE KS3_auto_Y" >> mujodico/docs/handoff_2026-12-01_pop/logs/geo/prior_swap_times.log
