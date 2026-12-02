#!/bin/bash
# mode-fixed backbone vs warm-start-only control on one seed (held cube task, honest law, fpjmr quick via the geo wrapper)
# usage: mode_run.sh <seed> <label> <with_schedule 0|1>
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
F=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts
S=$1; L=$2; W=$3
export XFLAGS="--from-us $P/results/auto/ws_GripperCubeLift_{seed}.npz"
[ "$W" = 1 ] && export MODE_SCHED=$P/results/auto/sched_GripperCubeLift_$S.npz
TASK=GripperCubeLiftH RESDIR=$P/results/auto/pol bash $F/fast.sh quick $S $L $P/scripts/geo/fpjmr_geo.sh PLAN_MODEL=GripperCubeLiftM03H EXPORT_PATCHED=0 JAX_PLATFORMS= MEMFRAC=0.2 TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap
