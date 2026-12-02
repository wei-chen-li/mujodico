#!/bin/bash
# HP8 box rounding variants from the SAME root moments (results/hp8/root_B): usage hp8_round_var.sh <tag> <extra pop_round flags...>
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
TAG=$1; shift; cd $P/scripts; export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1
mkdir -p $P/results/hp8/rnd_$TAG
for s in $(seq 0 19); do
  $PY hp8_round.py --model push_box_mj2 --N 16 --seed $s --traj $P/results/hp8/root_B/N16_s${s}_round.npz --sampler markov --rounds 12 --budget 900 --workers ${W:-12} --out $P/results/hp8/rnd_$TAG/N16_s$s.json "$@" 2>&1 | grep -E 'RESULT|rror' | cut -c1-300
done
echo "VAR $TAG done $(date +%T)"
