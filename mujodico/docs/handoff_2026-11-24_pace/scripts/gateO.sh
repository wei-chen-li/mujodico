#!/bin/bash
# usage: gateO.sh <label> [ENV=VAL ...]  -- old-example gate (vgate set, V14 flags) + AllegroPen s0 x2 + AllegroCube s0:2,
# run through plfv.py so the closure/smooth patches apply. Rows -> handoff_2026-11-22/results/vcycle/gateO.jsonl
L=$1; shift; for e in "$@"; do export "$e"; done
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
export SCRIPT=../../handoff_2026-11-23_bench/scripts/plfv.py
V=$(cat $H/results/vcycle/V14flags.txt)
( LOGSUF=_p1 $H/scripts/vplf.sh AllegroPen 0:1 ${L}p1 gateO.jsonl $V | tail -1 | sed "s/^/pen1: /"
  LOGSUF=_p2 $H/scripts/vplf.sh AllegroPen 0:1 ${L}p2 gateO.jsonl $V | tail -1 | sed "s/^/pen2: /"
  $H/scripts/vplf.sh AllegroCube 0:2 ${L} gateO.jsonl $V | tail -1 | sed "s/^/cube: /" ) &
$H/scripts/vgate.sh $L gateO.jsonl $V
wait; echo ALLDONE
