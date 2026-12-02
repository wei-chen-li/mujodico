#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export MUJOCO_GL=egl
P=mujodico/docs/handoff_2026-12-01_pop; R=$P/results; G=$R/geo; PY=".venv/bin/python $P/scripts/render_r2p.py"
Y=GripperCubeLift; TB=GripperTallBoxLift; CP=GripperCapsuleLift; FH=FingersSphere2dRandomizedHard
$PY honest $G/gifs/cubelift_s53.gif x $Y:53:$R/pol/plans/LFJr_${Y}_53.npz:"Backbone (honest)" $Y:53:$G/gifus/LPX_${Y}_53.npz:"LP prior + transfer (no polish)" > $G/gifs/r1.log 2>&1 &
$PY honest $G/gifs/tallbox_s3.gif x $TB:3:$G/pol/plans/BBTALL_${TB}_3.npz:"Backbone (honest)" $TB:3:$G/gifus/KSTALL_${TB}_3.npz:"Plan B: generated model + LP + KSEED" > $G/gifs/r2.log 2>&1 &
$PY honest $G/gifs/capsule_s17.gif x $CP:17:$G/pol/plans/BBCAP_${CP}_17.npz:"Backbone (honest)" $CP:17:$G/us/KSCAP_${CP}_17.npz:"Plan B transfer (P0)" $CP:17:$G/pol/plans/P2CAP_${CP}_17.npz:"Plan B polished (P2)" > $G/gifs/r3.log 2>&1 &
wait
$PY honest $G/gifs/capsule_s0_fragile.gif x $CP:0:$G/pol/plans/P2CAP_${CP}_0.npz:"Polished plan at dt = 0.05" $CP:0:$G/pol/plans/P2CAP_${CP}_0.npz:"Same controls at dt/2":2 > $G/gifs/r4.log 2>&1 &
$PY honest $G/gifs/grip3d_s45_s42.gif x $Y:45:$G/us/KSG3_${Y}_45.npz:"3D plan, s45 (solved)" $Y:42:$G/us/KSG3_${Y}_42.npz:"3D plan, s42 (cube tilts)" > $G/gifs/r5.log 2>&1 &
$PY base $G/gifs/fingers_s2_s12.gif x $FH:2:$G/us/F6_${FH}_2.npz:"Plan B transfer (P0), s2" $FH:2:$G/polish/plans/F6P2_${FH}_2.npz:"Plan B polished (P2), s2" $FH:12:$G/polish/plans/F6BASE_${FH}_12.npz:"Backbone V14, s12" $FH:12:$G/polish/plans/F6P2_${FH}_12.npz:"Plan B polished, s12" > $G/gifs/r6.log 2>&1 &
wait
echo "RENDER_DONE" >> $P/logs/geo/prior_swap_times.log
