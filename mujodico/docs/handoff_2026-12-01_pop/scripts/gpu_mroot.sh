#!/bin/bash
# usage: gpu_mroot.sh <model> <N> <seeds> <out prefix> [extra pop_mroot args]
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd $P; PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
M=$1; N=$2; S=$3; O=$4; shift 4
/usr/bin/time -v $PY scripts/pop_mroot.py --model $M --N $N --seeds $S --out $O "$@" 2>&1 | grep -v -E "FutureWarning|warnings.warn"
