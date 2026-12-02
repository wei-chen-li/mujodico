#!/bin/bash
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
# usage (via fast.sh): TASK=<held task, e.g. AllegroScrewdriverTH> fast.sh <mode> <seeds> <label> $A/scripts/tool_fast.sh [VAR=val ...]
# = the AllegroBarLift ABRRS line (held goal + held selection + robot rest, heavy-tool ramp <TASK>Heavy100 -> Heavy10 in the
# first exploration, slack deadband) on TASK; FEFF=1 adds servo-force effort (= ABRFS).  VGUARD=1 by default.
r=$1; lab=$2; shift 2
D=$repo
cd $D
env VGUARD=${VGUARD-1} IPPAS_JAX_CACHE=/tmp/$USER/mujodico_ippas_alg SLACK_W=1e-3 SLACK_F=3 PLAN_MODEL=${TASK}Heavy100 RAMP_MODEL=${TASK}Heavy10 \
  LFV=dumprs MEMFRAC=${MEMFRAC:-0.2} FFM=0.05 PLAN_STAGE=2 BLUR_SCHED=1:160:100 STAGE2_SIM=1 RAMP_N=100 HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 \
  RESDIR=$D/mujodico/docs/handoff_2026-11-30_allegro/results/gpu "$@" \
  bash mujodico/docs/handoff_2026-12-01_pop/scripts/geo/run_dump_geo.sh $TASK $r $lab g.jsonl --ip-guard 1 --ip-cap-first 170 --handoff-from auto ${FROM_US:+--from-us $FROM_US} $XFLAGS
