#!/bin/bash
# usage: tool_abr.sh <Base task, e.g. AllegroHammerH or AllegroHammerLiftH> <a:b> <label> [VAR=val ...]
# The AllegroBarLift ABRRS line with the task's own heavy ramp (<Base>Heavy100 -> <Base>Heavy10); FEFF=1 makes it ABRFS.
t=$1; r=$2; lab=$3; shift 3
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
cd $D
env VGUARD=${VGUARD-1} IPPAS_JAX_CACHE=/tmp/$USER/mujodico_ippas_tools SLACK_W=1e-3 SLACK_F=3 PLAN_MODEL=${t}Heavy100 RAMP_MODEL=${t}Heavy10 \
  LFV=dumprs MEMFRAC=${TOOL_MEMFRAC:-0.1} FFM=0.05 PLAN_STAGE=2 BLUR_SCHED=1:160:100 STAGE2_SIM=1 RAMP_N=100 HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 \
  RESDIR=$D/mujodico/docs/handoff_2026-11-29_tools/results/gpu "$@" \
  bash mujodico/docs/handoff_2026-11-25_mech/scripts/run_dump.sh $t $r $lab g.jsonl --ip-guard 1 --ip-cap-first 170 --handoff-from auto $XFLAGS
