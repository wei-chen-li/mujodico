#!/bin/bash
# E8.1 Plan B in 3D: grip3d markov rounding from a prior file set -> KSEED P0 (GripperCubeLift s40-79)
# usage: g3b.sh TAG TRAJPREFIX [pop_round args]
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
TAG=$1; TP=$2; shift 2
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1; t0=$(date +%s)
for s in $(seq 40 79); do
  while [ $(jobs -r | wc -l) -ge ${PAR:-3} ]; do sleep 2; done
  $PY scripts/pop_round.py --model grip3d --N 12 --seed $s --traj ${TP}_s${s}_round.npz --workers 4 --K 32 --top 8 --sampler markov "$@" \
     --out results/geo/rnd_${TAG}_s$s.json > results/geo/rnd_${TAG}_s$s.log 2>&1 &
done; wait
echo "ROUND_DONE $TAG $(( $(date +%s)-t0 )) s" >> logs/geo/prior_swap_times.log
bash scripts/geo/ks.sh KS_$TAG $TAG 40-79 Y
