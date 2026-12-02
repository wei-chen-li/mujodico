#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export MUJOCO_GL=egl
P=mujodico/docs/handoff_2026-12-01_pop; R=$P/results; G=$R/geo; PY=".venv/bin/python $P/scripts/geo/render_wrap.py"
TB=GripperTallBoxLift; FH=FingersSphere2dRandomizedHard
$PY honest $G/gifs/tallbox_s3.gif x $TB:3:$G/pol/plans/BBTALL_${TB}_3.npz:"Backbone (honest)" $TB:3:$G/gifus/KSTALL_${TB}_3.npz:"Plan B (generated model, LP, KSEED)" > $G/gifs/r2.log 2>&1 &
$PY base $G/gifs/fingers_s2_s12.gif x $FH:2:$G/us/F6_${FH}_2.npz:"Plan B transfer (P0), s2" $FH:2:$G/polish/plans/F6P2_${FH}_2.npz:"Plan B polished (P2), s2" $FH:12:$G/polish/plans/F6BASE_${FH}_12.npz:"Backbone V14, s12" $FH:12:$G/polish/plans/F6P2_${FH}_12.npz:"Plan B polished, s12" > $G/gifs/r6.log 2>&1 &
wait
