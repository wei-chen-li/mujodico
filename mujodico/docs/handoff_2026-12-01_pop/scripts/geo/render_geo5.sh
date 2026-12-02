#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export MUJOCO_GL=egl JAX_PLATFORMS=cpu
P=mujodico/docs/handoff_2026-12-01_pop; G=$P/results/geo; U=$G/gifus; PY=".venv/bin/python $P/scripts/geo/render_wrap.py"
$PY honest $G/gifs/pen_fixed_s0.gif x AllegroPenBoardLift20:0:$U/GIFPEN20_AllegroPenBoardLift20_0.npz:"Before (no lift delay)" AllegroPenBoardLift20:0:$U/GIFPENF_AllegroPenBoardLift20_0.npz:"With lift delay" AllegroPenBoardLift20:0:$U/GIFPENF_AllegroPenBoardLift20_0.npz:"With lift delay, dt/2":2 > $G/gifs/r13.log 2>&1 &
$PY honest $G/gifs/brush_fixed_s0.gif x AllegroBrushSweepLift20:0:$U/GIFBRF_AllegroBrushSweepLift20_0.npz:"Brush, with lift delay" AllegroBrushSweepLift20:0:$U/GIFBRF_AllegroBrushSweepLift20_0.npz:"Same controls at dt/2":2 > $G/gifs/r14.log 2>&1 &
$PY honest $G/gifs/cubelift_ksr_s53.gif x GripperCubeLift:53:$U/GIFKSR_GripperCubeLift_53.npz:"KSEED, robust-selected plan" GripperCubeLift:53:$U/GIFKSR_GripperCubeLift_53.npz:"Same controls at dt/2":2 > $G/gifs/r15.log 2>&1 &
wait
