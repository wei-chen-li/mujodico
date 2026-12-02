#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
for D in 0.004 0.006 0.008; do
  .venv/bin/python $P/scripts/geo/kseed.py --task GripperCapsuleLift --plans "$P/results/geo/rnd_E5cap_s{seed}_plans.npz" --seeds 0,1,2,3,4,5 --label E5cap_d$D \
     --delta $D --patches $P/results/geo/sec2d_GripperCapsuleLift.npz --out $P/results/geo/p0.jsonl > $P/logs/geo/ks_E5cap_d$D.log 2>&1 &
done; wait
echo "P0_DONE E5cap_delta" >> $P/logs/geo/prior_swap_times.log
