#!/bin/bash
# usage: pol.sh <seeds> <label> <task> [extra XFLAGS...]   honest law (judge-only gate + TRUE_STEP), fpjmr quick, GPU
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
F=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts
S=$1; L=$2; TK=$3; shift 3
export XFLAGS="$*"
TASK=$TK RESDIR=$P/results/geo/pol MODE=${MODE:-quick} bash $F/fast.sh ${MODE:-quick} $S $L $F/fpjmr.sh JAX_PLATFORMS= MEMFRAC=0.2 TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap $POL_EXTRA
