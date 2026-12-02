#!/bin/bash
# dt-0.02 tool lifts: same LP-prior plans (rnd_PENLP / BRLP / SPLP; the abstract plan is time-step free) -> xfer_tool on <Tool>Lift20, honest
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu
TASK=$1; PT=$2; LAB=$3
for r in 0 1 2 3; do ch=$(seq -s, $r 4 19)
  .venv/bin/python $P/scripts/geo/xfer_tool.py --task $TASK --plans "$P/results/geo/rnd_${PT}_s{seed}_plans.npz" --seeds $ch --law honest \
     --label $LAB --top 4 --track 3 --arrival 4 --ilc 2 --out $P/results/geo/p0_tool.jsonl > $P/logs/geo/xt_${LAB}_$r.log 2>&1 &
done; wait
echo "P0_DONE $LAB" >> $P/logs/geo/prior_swap_times.log
