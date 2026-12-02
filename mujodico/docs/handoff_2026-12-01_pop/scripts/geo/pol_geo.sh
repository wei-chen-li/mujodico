#!/bin/bash
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
# usage: pol.sh <seeds> <label> <task> [extra XFLAGS...]   honest law (judge-only gate + TRUE_STEP), fpjmr quick, GPU
P=$repo/mujodico/docs/handoff_2026-12-01_pop
F=$repo/mujodico/docs/handoff_2026-11-30_speed/scripts
S=$1; L=$2; TK=$3; shift 3
export XFLAGS="$*"
TASK=$TK RESDIR=$P/results/geo/pol MODE=${MODE:-quick} bash $F/fast.sh ${MODE:-quick} $S $L $F/fpjmr.sh JAX_PLATFORMS= MEMFRAC=0.2 TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap $POL_EXTRA
