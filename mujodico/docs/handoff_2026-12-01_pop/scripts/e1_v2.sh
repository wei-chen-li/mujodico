#!/bin/bash
# E1 v2 (push_t_mj2, free cells): REL for 30 seeds with one x0-pinned build, then RND+MFX (K 16) per seed.
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
M=${M:-push_t_mj2}; D=${D:-2}; W=${W:-8}
cd $P/scripts; export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p $P/results/e1/root$D $P/results/e1/rnd$D
( /usr/bin/time -v $PY pop_root_mpc.py --model $M --N 28 --seeds 0:30 --out $P/results/e1/root$D 2>&1 | grep -E 'BUILD|RESULT|Maximum res|Elapsed|Error|rror' | cut -c1-1500 ) &
for s in $(seq 0 29); do
  R=$P/results/e1/root$D/N28_s${s}_round.npz; O=$P/results/e1/rnd$D/N28_s$s.json
  until [ -f $R ]; do sleep 10; done; sleep 2
  [ -f $O ] && continue
  echo "seed $s round start $(date +%T)"
  JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 $PY pop_round.py --model $M --N 28 --seed $s --traj $R --K 16 --workers $W --out $O 2>&1 | grep -E 'RESULT|base:|round|Error' | cut -c1-1200
done
wait
