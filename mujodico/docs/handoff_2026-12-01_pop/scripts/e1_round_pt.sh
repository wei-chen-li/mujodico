#!/bin/bash
# E1 v2 RND+MFX with the Markov (transition-feasible) sampler: pop_round_pt.py K 32, 12 local-search rounds.
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
cd $P/scripts; export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1
mkdir -p $P/results/e1/rnd2m
for s in $(seq ${1:-0} ${2:-29}); do
  R=$P/results/e1/root2/N28_s${s}_round.npz; O=$P/results/e1/rnd2m/N28_s$s.json
  until [ -f $R ]; do sleep 10; done; sleep 2
  [ -f $O ] && continue
  echo "seed $s start $(date +%T)"
  $PY pop_round_pt.py --model push_t_mj2 --N 28 --seed $s --traj $R --K 32 --rounds 12 --budget 900 --workers ${W:-8} --out $O 2>&1 | grep -E 'RESULT|Error' | cut -c1-600
done
