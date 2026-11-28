#!/bin/bash
# usage: gateO2.sh <mode>   rerun pieces of gate O with the Gurobi license (pace_env.sh)
source /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/pace_env.sh
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
export SCRIPT=../../handoff_2026-11-23_bench/scripts/plfv.py
V=$(cat $H/results/vcycle/V14flags.txt)
SM="SMOOTH_OV=10 SMOOTH_VMAX=0.3"
run() { local L=$1 T=$2 R=$3; shift 3; env "$@" $H/scripts/vplf.sh $T $R $L gateO.jsonl $V | tail -1 | sed "s/^/$L $T: /"; }
if [ "$1" = probe ]; then
  for T in PushSphere2d:0:10 PushMultiSphere2d:0:6 PushSphere2dHard:0:10; do run ONS0 ${T%%:*} ${T#*:} X=0; done
  for w in 0.1 0.3; do for T in PushSphere2d:0:10 PushMultiSphere2d:0:6 PushSphere2dHard:0:10; do
    run OSJ$w ${T%%:*} ${T#*:} SMOOTH_JV=$w; done; done
else
  ( LOGSUF=_p1 run OSJ1p1 AllegroPen 0:1 SMOOTH_JV=1 $SM; LOGSUF=_p2 run OSJ1p2 AllegroPen 0:1 SMOOTH_JV=1 $SM
    LOGSUF=_p1 run OCJ1p1 AllegroPen 0:1 CLOSURE_W=0.3 CLOSURE_ELL=0.05 SMOOTH_JV=1 $SM
    LOGSUF=_p2 run OCJ1p2 AllegroPen 0:1 CLOSURE_W=0.3 CLOSURE_ELL=0.05 SMOOTH_JV=1 $SM ) &
  run OSJ1 FingersSphere2dRandomizedHardLong 0:24 SMOOTH_JV=1 $SM
  run OCJ1 FingersSphere2dRandomizedHardLong 0:24 CLOSURE_W=0.3 CLOSURE_ELL=0.05 SMOOTH_JV=1 $SM
  wait
fi
echo ALLDONE
