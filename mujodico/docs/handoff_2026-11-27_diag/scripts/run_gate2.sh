#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=mujodico/docs/handoff_2026-11-27_diag; O=$D/results/deadend; V=mujodico/docs/handoff_2026-11-22/results/vcycle/plans
P=".venv/bin/python $D/scripts/check_deadend.py"
( for T in PushSphere2d PushSphere2dHard PushBox2d PushMultiSphere2d PushT2dHard PushSquareKnobTable; do $P gate $V GN2 $T 0:30; done > $O/gate2_push.txt 2>&1 ) &
( for T in FingersSphere2dRandomized FingersSphere2dRandomizedHardLong; do $P gate $V GN2 $T 0:30; done > $O/gate2_fingers.txt 2>&1 ) &
( for T in AllegroBallTableHard AllegroCube AllegroPen; do $P gate $V GN2 $T 0:30; done > $O/gate2_allegro.txt 2>&1 ) &
wait
