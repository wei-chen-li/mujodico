#!/bin/bash
# usage: full_range.sh <a:b> <label> [extra env as VAR=val ...]  -- KHCLF FULL run line (TRANSFER.md), PLAN_MODEL overridable via env
r=$1; lab=$2; shift 2   # 2026-11-29 pace: seed RANGE a:b (one compile per line)
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
env PB_CLEAN=1 STAGE2_FIX=1 STAGE2_SRC=last FCAP=${FCAP-0.5} FCAP_STAGE=2 STAGE2_SIM=1 \
  PLAN_MODEL=${PLAN_MODEL:-GripperCubeStackHeavy100} PLAN_STAGE=2 ROUND_MODE=ncorep JAX_PLATFORMS=cpu LFV=dumprs IP_TRACE=1 \
  ROUND_SPLIT=1 ROUND_G=0.001 ROUND_GJ=0 BLUR_SCHED=${BLUR:-1:320:100} RESDIR=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_local/results/cpu \
  "$@" bash mujodico/docs/handoff_2026-11-25_mech/scripts/run_dump.sh ${TASK:-GripperCubeStack} $r $lab c.jsonl \
  --ip-guard 1 --ip-cap-first ${CAPF:-330} --ip-guard-tau 0.3 --handoff-from autobest --effort-amax 0.1 --effort-act 6,7 --ip-reproject 8 $XFLAGS
