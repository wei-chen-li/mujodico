#!/bin/bash
# E5 Plan B end to end (planar stand-in, no hand-written model): section patches -> SA-1 LP prior (sa1m)
# -> Markov rounding in the generated cell model -> KSEED P0 (honest judge, dt/2 on best)
# usage: e5_planb.sh TASK KWTAG SEEDS(a-b) LABEL
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
TASK=$1; KT=$2; S=$3; LAB=$4; R=results/geo
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_PLATFORMS=cpu
KW="{\"dmax\": 0.03, \"patches\": \"$P/$R/sec2d_$TASK.npz\", \"seedmap\": \"$P/$R/kw_$KT.json\"}"
t0=$(date +%s)
# Plan B prior = sa1m: SA-1 LP, straight nominal path, L-inf reach, 20% uniform mix (E1 winner)
$PY scripts/geo/wrench_lp.py --model gen_pinch --seeds $S --kw "$KW" --lp sa1 --metric inf --mix 0.2 --out $R/${LAB}_pr > logs/geo/lp_${LAB}.log 2>&1
a=${S%-*}; b=${S#*-}
for s in $(seq $a $b); do
  while [ $(jobs -r | wc -l) -ge ${PAR:-2} ]; do sleep 2; done
  OMP_NUM_THREADS=1 $PY scripts/geo/round_geo.py --model gen_pinch --N 15 --seed $s --traj $R/${LAB}_pr_s${s}_round.npz --workers ${W:-4} \
     --K 32 --top 8 --sampler markov ${RARGS:-} --kw "$KW" --out $R/rnd_${LAB}_s$s.json > $R/rnd_${LAB}_s$s.log 2>&1 &
done; wait
echo "ROUND_DONE $LAB $(( $(date +%s)-t0 )) s" >> logs/geo/prior_swap_times.log
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; NC=4
for r in $(seq 0 $((NC-1))); do ch=$(seq -s, $((a+r)) $NC $b)
  .venv/bin/python $P/scripts/geo/kseed.py --task $TASK --plans "$P/$R/rnd_${LAB}_s{seed}_plans.npz" --seeds $ch --label $LAB --patches $P/$R/sec2d_$TASK.npz \
     --top 8 --out $P/$R/p0.jsonl > $P/logs/geo/ks_${LAB}_$r.log 2>&1 &
done; wait
echo "P0_DONE $LAB" >> $P/logs/geo/prior_swap_times.log
