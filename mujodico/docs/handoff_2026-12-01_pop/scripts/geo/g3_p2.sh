#!/bin/bash
# 3D Plan B: KSEED best controls per seed (CPU) -> wait for the next GPU allocation (geo_g3) -> P2 polish, honest judge
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
.venv/bin/python $P/scripts/geo/kseed.py --task GripperCubeLift --plans "$P/results/geo/rnd_g3nw_Y_s{seed}_plans.npz" --seeds $(seq -s, 40 79) --label KSG3 \
   --out $P/results/geo/p0_ksg3.jsonl --save-us $P/results/geo/us --fine 0 > $P/logs/geo/ks_KSG3.log 2>&1
J=$(squeue -u gchou3 -n geo_g3 -h -o %i | head -1)
until squeue -j $J -h -o %T 2>/dev/null | grep -q RUNNING; do sleep 30; squeue -j $J -h >/dev/null 2>&1 || exit 0; done
srun --jobid=$J --overlap -n1 -N1 bash $P/scripts/geo/pol_geo.sh $(seq -s, 40 79) P2G3 GripperCubeLift --from-us $P/results/geo/us/KSG3_GripperCubeLift_{seed}.npz > $P/logs/geo/pol_P2G3.log 2>&1
echo "P2_DONE P2G3" >> $P/logs/geo/prior_swap_times.log
