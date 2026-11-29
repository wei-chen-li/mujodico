#!/bin/bash
# usage: allegro_abrrs.sh <a:b> <label> [VAR=val ...] -- ABRRS line (TRANSFER.md); PLAN_MODEL / RAMP_MODEL / XFLAGS overridable
r=$1; lab=$2; shift 2
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
env SLACK_W=${SLACK_W-1e-3} SLACK_F=${SLACK_F-3} PLAN_MODEL=${PLAN_MODEL:-AllegroBarLiftHHeavy100} RAMP_MODEL=${RAMP_MODEL-AllegroBarLiftHHeavy10} \
  LFV=dumprs MEMFRAC=${MEMFRAC:-0.4} FFM=0.05 PLAN_STAGE=2 BLUR_SCHED=1:160:100 STAGE2_SIM=1 RAMP_N=${RAMP_N-100} HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 \
  RESDIR=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_local/results/gpu "$@" \
  bash mujodico/docs/handoff_2026-11-25_mech/scripts/run_dump.sh ${TASK:-AllegroBarLiftH} $r $lab g.jsonl --ip-guard 1 --ip-cap-first 170 --handoff-from auto $XFLAGS
