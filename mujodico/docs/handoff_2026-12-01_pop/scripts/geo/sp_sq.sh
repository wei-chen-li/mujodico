#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu
for SQ in 0.02 0.03; do LAB=SP20Q${SQ#0.}
  for r in 0 1 2 3; do ch=$(seq -s, $r 4 19)
    .venv/bin/python $P/scripts/geo/xfer_tool.py --task AllegroSpatulaFlipLift20 --plans "$P/results/geo/rnd_SPLP_s{seed}_plans.npz" --seeds $ch --law honest \
       --label $LAB --top 4 --track 3 --arrival 8 --ilc 2 --select robust --fine 2 --sq-extra $SQ --out $P/results/geo/p0_tool.jsonl > $P/logs/geo/xt_${LAB}_$r.log 2>&1 &
  done
done; wait
echo "P0_DONE sp_sq" >> $P/logs/geo/prior_swap_times.log
