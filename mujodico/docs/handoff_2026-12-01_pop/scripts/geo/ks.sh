#!/bin/bash
# E4: KSEED P0 on existing rounded plans. usage: ks.sh LABEL PLANTAG SEEDS(a-b) FAM(A|Y) [kseed args]
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
LAB=$1; PT=$2; S=$3; FAM=$4; shift 4
case $FAM in A) TASK=GripperCubeLiftAligned;; Y) TASK=GripperCubeLift;; *) TASK=$FAM;; esac
while [ $(ls $P/results/geo/rnd_${PT}_s*.json 2>/dev/null | wc -l) -lt $(( ${S#*-} - ${S%-*} + 1 )) ]; do sleep 30; done
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
a=${S%-*}; b=${S#*-}; NC=${NC:-4}
for r in $(seq 0 $((NC-1))); do ch=$(seq -s, $((a+r)) $NC $b)
  .venv/bin/python $P/scripts/geo/kseed.py --task $TASK --plans "$P/results/geo/rnd_${PT}_s{seed}_plans.npz" --seeds $ch --label $LAB \
     --top 8 --out $P/results/geo/p0.jsonl "$@" > $P/logs/geo/ks_${LAB}_$r.log 2>&1 &
done; wait
echo "P0_DONE $LAB" >> $P/logs/geo/prior_swap_times.log
