#!/bin/bash
# grasped sym held stack (G2SHR line, fixes round) -- usage: g2.sh <a:b> <label> [VAR=val ...]
r=$1; lab=$2; shift 2
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; cd $D
env HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 ROUND_MODE=ncore JAX_PLATFORMS=cpu LFV=dumprs IP_TRACE=1 ROUND_SPLIT=1 ROUND_G=0.001 ROUND_GJ=0 \
  BLUR_SCHED=1:320:100 RESDIR=$D/mujodico/docs/handoff_2026-11-29_local/results/cpu "$@" \
  bash mujodico/docs/handoff_2026-11-25_mech/scripts/run_dump.sh GripperCubeStackGraspedSymH $r $lab c.jsonl \
  --ip-guard 1 --ip-cap-first 330 --ip-guard-tau 0.3 --handoff-from autobest
