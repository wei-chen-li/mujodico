#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1; t0=$(date +%s); TAG=g3nw_Y
for s in $(seq 40 79); do
  while [ $(jobs -r | wc -l) -ge ${PAR:-3} ]; do sleep 2; done
  $PY scripts/geo/round_geo.py --model grip3d_nw --N 12 --seed $s --traj results/geo/g3lp2_Y_s${s}_round.npz --workers 4 --K 32 --top 8 --sampler markov \
     --out results/geo/rnd_${TAG}_s$s.json > results/geo/rnd_${TAG}_s$s.log 2>&1 &
done; wait
echo "ROUND_DONE $TAG $(( $(date +%s)-t0 )) s" >> logs/geo/prior_swap_times.log
bash scripts/geo/ks.sh KS_$TAG $TAG 40-79 Y
