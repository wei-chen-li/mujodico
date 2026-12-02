#!/bin/bash
# HP8 (2026-12-01): the old-example gate GN2 (gateN.sh: V14 flags + --ip-guard-tau 0.3 --handoff-from autosim, LFV=next,
# HFA=auto) run THROUGH the R2P wrapper plfv_r2p.py (plfv_dump.py unchanged + r2p_tasks; PROX_RHO unset) under the base law.
# Same task list / seeds as gateN.sh (vgateA set 112 + AllegroPen x2 + AllegroCube 0:2). usage: gate_hp8.sh <label>
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
source /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/pace_env.sh
unset PROX_RHO PROX_US TGATE TGATE_SCOPE TRUE_STEP
L=$1; export LFV=next HFA=${HFA-auto} EXTRA="--ip-guard-tau 0.3 --handoff-from autosim"
export SCRIPT=${SCRIPT:-$P/scripts/plfv_r2p.py}
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
V="$(cat $H/results/vcycle/V14flags.txt) $EXTRA"
echo "gate_hp8 $L: SCRIPT=$SCRIPT LFV=$LFV flags: $V  host $(hostname) $(date +%T)"
S=$P/scripts/vplf_hp8.sh
( LOGSUF=_p1 $S AllegroPen 0:1 ${L}p1 gate.jsonl $V | tail -1 | sed "s/^/pen1: /"
  LOGSUF=_p2 $S AllegroPen 0:1 ${L}p2 gate.jsonl $V | tail -1 | sed "s/^/pen2: /"
  $S AllegroCube 0:2 ${L} gate.jsonl $V | tail -1 | sed "s/^/cube: /" ) &
for TR in FingersSphere2dRandomizedHardLong:0:24 FingersSphere2dRandomized:0:24 PushSphere2d:0:10 PushSphere2dHard:0:10 AllegroBallTableHard:0:10 PushMultiSphere2d:0:6 PushBox2d:0:6 PushSquareKnobTable:0:20; do
  T=${TR%%:*}; R=${TR#*:}
  $S $T $R $L gate.jsonl $V | tail -1 | sed "s/^/$T: /"
done
wait; echo "ALLDONE $(date +%T)"
