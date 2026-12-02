#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export MUJOCO_GL=egl JAX_PLATFORMS=cpu
P=mujodico/docs/handoff_2026-12-01_pop; R=$P/results; G=$R/geo; U=$G/gifus; PY=".venv/bin/python $P/scripts/geo/render_wrap.py"
ST=GripperCubeStack; SD=AllegroScrewdriverLift20H
$PY honest $G/gifs/stack_s15.gif x $ST:15:$G/us/KSSTK_${ST}_15.npz:"Plan B transfer (P0)" $ST:15:$G/pol/plans/P2STK_${ST}_15.npz:"Plan B polished (P2)" $ST:15:$G/pol/plans/P2STK_${ST}_15.npz:"P2 at dt/2":2 > $G/gifs/r7.log 2>&1 &
$PY honest $G/gifs/allegro_bar_lp_s0.gif x AllegroBBarLift20H:0:$U/GIFALG_AllegroBBarLift20H_0.npz:"LP prior + transfer" AllegroBBarLift20H:0:$U/GIFALG_AllegroBBarLift20H_0.npz:"Same controls at dt/2":2 > $G/gifs/r8.log 2>&1 &
$PY honest $G/gifs/sdriver_lp_s0.gif x $SD:0:$R/pol/plans/SDJ_${SD}_0.npz:"Backbone (honest)" $SD:0:$U/GIFSD_${SD}_0.npz:"LP prior + transfer" > $G/gifs/r9.log 2>&1 &
wait
$PY honest $G/gifs/spatula_s1.gif x AllegroSpatulaFlipLift:1:$U/GIFSP40_AllegroSpatulaFlipLift_1.npz:"dt 0.04, transfer" AllegroSpatulaFlipLift20:1:$U/GIFSP20_AllegroSpatulaFlipLift20_1.npz:"dt 0.02, transfer" AllegroSpatulaFlipLift20:1:$U/GIFSP20_AllegroSpatulaFlipLift20_1.npz:"dt 0.02 plan at dt/2":2 > $G/gifs/r10.log 2>&1 &
$PY honest $G/gifs/pen_s0.gif x AllegroPenBoardLift20:0:$U/GIFPEN20_AllegroPenBoardLift20_0.npz:"Pen at dt 0.02, transfer" > $G/gifs/r11.log 2>&1 &
$PY honest $G/gifs/grip3d_p2_s47.gif x GripperCubeLift:47:$G/us/KSG3_GripperCubeLift_47.npz:"3D plan, transfer (P0)" GripperCubeLift:47:$G/pol/plans/P2G3b_GripperCubeLift_47.npz:"3D plan, polished (P2)" > $G/gifs/r12.log 2>&1 &
wait
