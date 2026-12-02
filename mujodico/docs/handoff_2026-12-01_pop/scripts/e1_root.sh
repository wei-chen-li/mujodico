#!/bin/bash
# E1 REL: pop_root on push_t_mj for the given seeds (sequential in this process chain). usage: e1_root.sh N seed...
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd $P/scripts; export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
N=$1; shift
for s in "$@"; do
  [ -f $P/results/e1/root/N${N}_s$s.json ] && continue
  /usr/bin/time -v /storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python pop_root.py --model push_t_mj --N $N --seed $s \
     --out $P/results/e1/root/N${N}_s$s 2>&1 | grep -E 'RESULT|Maximum resident|Elapsed|Error|error' | cut -c1-3000
done
