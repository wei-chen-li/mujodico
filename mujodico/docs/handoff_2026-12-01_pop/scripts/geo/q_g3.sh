#!/bin/bash
# E8.1: grip3d (3D POP, supp cover) -> markov rounding -> KSEED P0 on GripperCubeLift s40-79 (no pinch-plane stand-in)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
while pgrep -f "bash scripts/geo/q_e[4]" >/dev/null; do sleep 30; done
while [ $(ls results/geo/g3s_Y_s*_round.npz 2>/dev/null | wc -l) -lt 40 ]; do sleep 30; pgrep -f "[g]pu_g3.sh" >/dev/null || [ -e /dev/null ]; done
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1; t0=$(date +%s)
for s in $(seq 40 79); do
  while [ $(jobs -r | wc -l) -ge 2 ]; do sleep 2; done
  $PY scripts/pop_round.py --model grip3d --N 12 --seed $s --traj results/geo/g3s_Y_s${s}_round.npz --workers 4 --K 32 --top 8 --sampler markov \
     --out results/geo/rnd_g3s_Y_s$s.json > results/geo/rnd_g3s_Y_s$s.log 2>&1 &
done; wait
echo "ROUND_DONE g3s_Y $(( $(date +%s)-t0 )) s" >> logs/geo/prior_swap_times.log
bash scripts/geo/ks.sh KS_g3s_Y g3s_Y 40-79 Y
