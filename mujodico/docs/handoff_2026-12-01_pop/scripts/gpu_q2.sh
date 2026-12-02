#!/bin/bash
# E0-k: kappa sweep on push_bot (default cover), N = 10 and 30
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd $P; PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p results/e0k
for N in 10 30; do for k in 0 1e-4 1e-3 1e-2; do
  $PY scripts/pop_root.py --model push_bot_kap --N $N --cover default --kw "{\"kap\": $k}" --out results/e0k/pb_N${N}_k$k > logs/e0k_N${N}_k$k.log 2>&1
done; done
