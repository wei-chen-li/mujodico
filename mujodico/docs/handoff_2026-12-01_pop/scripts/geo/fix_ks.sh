#!/bin/bash
# fix 1 on the gripper KSEED P0 runs: robust plan selection (--select robust --fine 2), same plans as before
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; G=$P/results/geo
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu
K=".venv/bin/python $P/scripts/geo/kseed.py --select robust --fine 2 --out $G/p0.jsonl"
for r in 0 1 2 3; do $K --task GripperCubeLift --plans "$G/rnd_auto_Y_s{seed}_plans.npz" --seeds $(seq -s, $((40+r)) 4 79) --label KSR_auto_Y > $P/logs/geo/ksr_y_$r.log 2>&1 & done; wait
for r in 0 1; do $K --task GripperTallBoxLift --plans "$G/rnd_E5tall_s{seed}_plans.npz" --patches $G/sec2d_GripperTallBoxLift.npz --seeds $(seq -s, $r 2 19) --label KSR_tall > $P/logs/geo/ksr_tall_$r.log 2>&1 & done
S=$(cd $G; ls rnd_STKLP_s*_plans.npz | sed 's/rnd_STKLP_s//; s/_plans.npz//' | sort -n)
SA=$(echo $S | tr ' ' '\n' | awk 'NR%2==1' | paste -sd,); SB=$(echo $S | tr ' ' '\n' | awk 'NR%2==0' | paste -sd,)
for ch in $SA $SB; do KSEED_YAW_GOAL=1 $K --task GripperCubeStack --plans "$G/rnd_STKLP_s{seed}_plans.npz" --seeds $ch --label KSR_STK > $P/logs/geo/ksr_stk_$ch.log 2>&1 & done; wait
S3=$(cd $G; ls rnd_g3nw_Y_s*_plans.npz | sed 's/rnd_g3nw_Y_s//; s/_plans.npz//' | sort -n)
for r in 0 1 2 3; do ch=$(echo $S3 | tr ' ' '\n' | awk -v r=$r 'NR%4==r' | paste -sd,); $K --task GripperCubeLift --plans "$G/rnd_g3nw_Y_s{seed}_plans.npz" --seeds $ch --label KSR_g3nw > $P/logs/geo/ksr_g3_$r.log 2>&1 & done; wait
echo "P0_DONE fix_ks" >> $P/logs/geo/prior_swap_times.log
