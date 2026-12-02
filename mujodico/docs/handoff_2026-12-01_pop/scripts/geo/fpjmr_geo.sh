#!/bin/bash
# usage: fpjmr.sh <a:b> <label> [VAR=val ...] -- cube-lift FPJMR line exactly as handoff_2026-11-25_mech/results/nx (34/40 on s40-79,
# CPU) minus the per-iteration dumps; device follows JAX_PLATFORMS (unset = GPU).  Extra flags via XFLAGS.  Rows -> $RESDIR/full.jsonl
r=$1; lab=$2; shift 2
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
env PLAN_MODEL=GripperCubeLiftM03 PLAN_STAGE=2 STAGE2_SIM=1 ROUND_MODE=ncorep LFV=dumprp IP_TRACE=1 ROUND_SPLIT=1 ROUND_G=0.001 ROUND_GJ=0 \
  BLUR_SCHED=1:320:100 RESDIR=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/results/cube "$@" \
  bash mujodico/docs/handoff_2026-12-01_pop/scripts/geo/run_dump_geo.sh ${TASK:-GripperCubeLift} $r $lab full.jsonl \
  --ip-guard 1 --ip-cap-first 330 --ip-guard-tau 0.3 --handoff-from autobest --effort-amax 0.1 --effort-act 6,7 --ip-reproject 8 $XFLAGS
