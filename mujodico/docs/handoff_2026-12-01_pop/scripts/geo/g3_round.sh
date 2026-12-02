#!/bin/bash
# grip3d (supp cover) markov rounding s40-79 -> KSEED P0 on GripperCubeLift
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1; t0=$(date +%s)
for s in $(seq 40 79); do
  while [ $(jobs -r | wc -l) -ge ${PAR:-2} ]; do sleep 2; done
  $PY scripts/pop_round.py --model grip3d --N 12 --seed $s --traj results/geo/g3s_Y_s${s}_round.npz --workers 4 --K 32 --top 8 --sampler markov \
     --out results/geo/rnd_g3s_Y_s$s.json > results/geo/rnd_g3s_Y_s$s.log 2>&1 &
done; wait
echo "ROUND_DONE g3s_Y $(( $(date +%s)-t0 )) s" >> logs/geo/prior_swap_times.log
bash scripts/geo/ks.sh KS_g3s_Y g3s_Y 40-79 Y
