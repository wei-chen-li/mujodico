#!/bin/bash
# Dead-end test validation on stored plans (2026-11-27 diag); outputs in results/deadend/
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=mujodico/docs/handoff_2026-11-27_diag; O=$D/results/deadend; R=mujodico/docs/handoff_2026-11-25_mech/results; V=mujodico/docs/handoff_2026-11-22/results/vcycle/plans
P=".venv/bin/python $D/scripts/check_deadend.py"
( for L in K2 KZ10 KPJMR; do $P final $R/nx/plans $L GripperCubeStack 0:20; done > $O/final_stack.txt 2>&1
  for L in CCZ10 CCZ30 CCZ10XYT CCXYT; do $P final $R/dg/plans $L GripperCapsuleCarry 0:10 GripperCapsuleCarry${L#CC}; done > $O/final_carry.txt 2>&1 ) &
( $P final $R/cx/plans FPJMR GripperCubeLift 0:40 > $O/final_lift_0-39.txt 2>&1; $P final $R/nx/plans FPJMR GripperCubeLift 40:80 > $O/final_lift_40-79.txt 2>&1 ) &
( $P handoff $R/nx FPJMR GripperCubeLift 40:80 $R/nx/full.jsonl > $O/handoff_FPJMR.txt 2>&1 ) &
( for T in PushSphere2d PushSphere2dHard PushBox2d PushMultiSphere2d PushT2dHard PushSquareKnobTable FingersSphere2dRandomized FingersSphere2dRandomizedHardLong; do $P gate $V GN2 $T 0:30; done > $O/gate.txt 2>&1
  for T in AllegroCube AllegroPen AllegroBallTableHard; do $P gate $V GN2 $T 0:30; done > $O/gate_allegro.txt 2>&1 ) &
wait
