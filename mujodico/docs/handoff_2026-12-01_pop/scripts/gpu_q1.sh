#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd $P; PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
$PY scripts/e0b.py --model spot:push_t --N 30 --iters 5,10,15,20,30,80 --out results/e0/e0b_push_t > logs/e0b_push_t.log 2>&1 &
/usr/bin/time -v $PY scripts/pop_root.py --model pinch_lift --N 15 --out results/e2/pl_N15_default > logs/pl_N15_default.log 2>&1
wait
