#!/bin/bash
# usage: fpj_range.sh <a:b> <label> [VAR=val ...] -- lift recipe (FPJMR: light-A planning model in stage 1, no force cap) on a held
# stack task: TASK=<held task>, PLAN_MODEL=<its M03 model> (PLAN_MODEL='' -> plain A*, no staged model).  Rows c.jsonl.
r=$1; lab=$2; shift 2
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
env PLAN_MODEL=${PLAN_MODEL-} PLAN_STAGE=2 STAGE2_SIM=1 ROUND_MODE=ncorep JAX_PLATFORMS=cpu LFV=dumprs IP_TRACE=1 ROUND_SPLIT=1 ROUND_G=0.001 \
  ROUND_GJ=0 BLUR_SCHED=1:320:100 HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 RESDIR=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/results/cpu "$@" \
  bash mujodico/docs/handoff_2026-11-25_mech/scripts/run_dump.sh $TASK $r $lab c.jsonl \
  --ip-guard 1 --ip-cap-first 330 --ip-guard-tau 0.3 --handoff-from autobest --effort-amax ${EFF_AMAX:-0.1} --effort-act 6,7 --ip-reproject 8 $XFLAGS
