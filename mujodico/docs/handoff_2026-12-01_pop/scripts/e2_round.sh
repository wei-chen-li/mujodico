#!/bin/bash
# usage: e2_round.sh <model> <N> <seeds a-b> <root prefix> <out prefix> [extra pop_round args]   (CPU node; 3 seeds at a time x 8 workers)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd $P; PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
M=$1; N=$2; R=$3; RP=$4; OP=$5; shift 5
a=${R%-*}; b=${R#*-}
for s in $(seq $a $b); do
  while [ $(jobs -r | wc -l) -ge ${PAR:-3} ]; do sleep 2; done
  $PY scripts/pop_round.py --model $M --N $N --seed $s --traj ${RP}_s${s}_round.npz --workers ${W:-8} --out ${OP}_s${s}.json "$@" > ${OP}_s${s}.log 2>&1 &
done; wait
