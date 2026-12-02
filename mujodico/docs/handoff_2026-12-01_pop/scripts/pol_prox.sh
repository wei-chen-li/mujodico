#!/bin/bash
# usage: pol_prox.sh <seeds> <label> <task> <rho> <us pattern with {seed}> [extra XFLAGS]   honest law, fpjmr quick, proximal polish
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
F=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts
S=$1; L=$2; TK=$3; RHO=$4; US=$5; shift 5
export XFLAGS="--from-us $US $*"
TASK=$TK RESDIR=$P/results/pol EXPORT_PATCHED=0 bash $F/fast.sh ${MODE:-quick} $S $L $P/scripts/fpjmr_r2p.sh JAX_PLATFORMS= MEMFRAC=0.2 \
  TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap PLAN_MODEL=GripperCubeLiftM03Clk PROX_RHO=$RHO PROX_US=$US
