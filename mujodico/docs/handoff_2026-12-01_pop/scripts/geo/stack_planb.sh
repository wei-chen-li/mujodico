#!/bin/bash
# E8.3 cube stack: 3D LP prior (or uniform) -> markov rounding in grip3d_stack -> KSEED (goal yaw along the carry) P0, honest judge
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
TAG=$1; shift
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1; t0=$(date +%s)
KW="{\"seedmap\": \"$P/results/geo/kw_stack.json\"}"
for s in $(seq 0 19); do
  while [ $(jobs -r | wc -l) -ge ${PAR:-2} ]; do sleep 2; done
  $PY scripts/geo/round_geo.py --model grip3d_stack --N 16 --seed $s --traj results/geo/stklp_s${s}_round.npz --workers 4 --K 32 --top 8 --sampler markov \
     --kw "$KW" "$@" --out results/geo/rnd_${TAG}_s$s.json > results/geo/rnd_${TAG}_s$s.log 2>&1 &
done; wait
echo "ROUND_DONE $TAG $(( $(date +%s)-t0 )) s" >> logs/geo/prior_swap_times.log
KSEED_YAW_GOAL=1 bash scripts/geo/ks.sh KS_$TAG $TAG 0-19 GripperCubeStack --lim 0.003
