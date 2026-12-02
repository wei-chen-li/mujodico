#!/bin/bash
# E1 REL + RND/MFX chain: for each seed, pop_root (GPU) then pop_round --K 16 (CPU workers). usage: e1_chain.sh N workers seed...
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
cd $P/scripts; export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
N=$1; W=$2; shift 2
for s in "$@"; do
  R=$P/results/e1/root/N${N}_s$s
  if [ ! -f $R.json ]; then
    /usr/bin/time -v $PY pop_root.py --model push_t_mj --N $N --seed $s --out $R 2>&1 | grep -E 'RESULT|Maximum resident|Elapsed|Error|error' | cut -c1-3000
  fi
  O=$P/results/e1/rnd/N${N}_s$s.json
  if [ -f ${R}_round.npz ] && [ ! -f $O ]; then
    JAX_PLATFORMS=cpu $PY pop_round.py --model push_t_mj --N $N --seed $s --traj ${R}_round.npz --K 16 --workers $W --out $O 2>&1 | grep -E 'RESULT|base:|round|Error' | cut -c1-1500
  fi
done
