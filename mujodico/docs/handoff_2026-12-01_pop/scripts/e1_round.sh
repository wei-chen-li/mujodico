#!/bin/bash
# E1 RND + MFX: pop_round --K 16 per seed as soon as its root moments exist. usage: e1_round.sh workers a b
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
cd $P/scripts; export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1
W=$1
for s in $(seq $2 $3); do
  R=$P/results/e1/root/N28_s${s}_round.npz; O=$P/results/e1/rnd/N28_s$s.json
  until [ -f $R ]; do sleep 20; done; sleep 2
  [ -f $O ] && continue
  echo "seed $s start $(date +%T)"
  $PY pop_round.py --model push_t_mj --N 28 --seed $s --traj $R --K 16 --workers $W --out $O 2>&1 | grep -E 'RESULT|base:|round|Error' | cut -c1-1200
done
