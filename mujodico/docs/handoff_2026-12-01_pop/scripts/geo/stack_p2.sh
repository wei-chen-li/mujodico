#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
S=$(cd $P/results/geo; ls rnd_STKLP_s*_plans.npz | sed 's/rnd_STKLP_s//; s/_plans.npz//' | sort -n | tr '\n' ',' | sed 's/,$//')
KSEED_YAW_GOAL=1 JAX_PLATFORMS=cpu .venv/bin/python $P/scripts/geo/kseed.py --task GripperCubeStack --plans "$P/results/geo/rnd_STKLP_s{seed}_plans.npz" --seeds $S \
   --label KSSTK --out $P/results/geo/p0_ksstk.jsonl --save-us $P/results/geo/us --fine 0 > $P/logs/geo/ks_KSSTK.log 2>&1
srun --jobid=7467959 --overlap -n1 -N1 bash $P/scripts/geo/pol_geo.sh $S P2STK GripperCubeStack --from-us $P/results/geo/us/KSSTK_GripperCubeStack_{seed}.npz > $P/logs/geo/pol_P2STK.log 2>&1
echo "P2_DONE P2STK" >> $P/logs/geo/prior_swap_times.log
