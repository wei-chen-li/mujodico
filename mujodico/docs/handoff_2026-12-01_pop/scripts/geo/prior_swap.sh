#!/bin/bash
# E1 driver: one prior arm through the unchanged R2P pipeline: pop_round.py (markov K32 top 8) -> xfer_grip.py P0 (honest judge, dt/2 on best)
# usage: prior_swap.sh TAG TRAJPREFIX SEEDS(a-b) FAMILY(A|Y) [extra pop_round args, e.g. --prior uniform]
# TRAJPREFIX: <prefix>_s<seed>_round.npz (moments from pop_mroot.py or LP prior from wrench_lp.py)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
TAG=$1; TP=$2; S=$3; FAM=$4; shift 4
if [ $FAM = A ]; then YAW=false; TASK=GripperCubeLiftAligned; else YAW=true; TASK=GripperCubeLift; fi
KW="{\"dmax\": 0.03, \"pad_dz\": 0.02, \"yaw\": $YAW}"
mkdir results/geo/lock_$TAG 2>/dev/null || { echo "skip $TAG (taken)"; exit 0; }   # one queue per arm
t0=$(date +%s)
PAR=${PAR:-2} W=${W:-4} bash scripts/e2_round.sh pinch_lift 15 $S $TP results/geo/rnd_$TAG --K 32 --top 8 --sampler markov --kw "$KW" "$@"
t1=$(date +%s); echo "ROUND_DONE $TAG $((t1-t0)) s" >> logs/geo/prior_swap_times.log
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
a=${S%-*}; b=${S#*-}; NC=${NC:-4}
for r in $(seq 0 $((NC-1))); do ch=$(seq -s, $((a+r)) $NC $b)
  [ -z "$ch" ] && continue
  ls $P/results/geo/rnd_${TAG}_s*_plans.npz >/dev/null 2>&1 || break
  .venv/bin/python $P/scripts/xfer_grip.py --task $TASK --plans "$P/results/geo/rnd_${TAG}_s{seed}_plans.npz" --seeds $ch --law honest --label $TAG \
     --top 8 --out $P/results/geo/p0.jsonl > $P/logs/geo/p0_${TAG}_$r.log 2>&1 &
done; wait
echo "P0_DONE $TAG $(( $(date +%s)-t1 )) s" >> $P/logs/geo/prior_swap_times.log
