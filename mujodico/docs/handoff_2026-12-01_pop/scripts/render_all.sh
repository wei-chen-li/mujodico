#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export MUJOCO_GL=egl
P=mujodico/docs/handoff_2026-12-01_pop; R=$P/results; PY=".venv/bin/python $P/scripts/render_r2p.py"
A=GripperCubeLiftAligned; Y=GripperCubeLift
$PY honest $R/gifs/aligned_s5.gif x $A:5:$R/pol/plans/ALJ_${A}_5.npz:"Backbone (honest)" $A:5:$R/pol/plans/R2P2d03_${A}_5.npz:"R2P: relax, round, polish" &
$PY honest $R/gifs/aligned_s12_p0.gif x $A:12:$R/pol/plans/ALJ_${A}_12.npz:"Backbone (honest)" $A:12:$R/e3/us/R2P0d03_${A}_12.npz:"R2P plan, no polish (P0)" &
$PY honest $R/gifs/yaw_s53.gif x $Y:53:$R/pol/plans/LFJr_${Y}_53.npz:"Backbone (honest)" $Y:53:$R/pol/plans/R2P2Y_${Y}_53.npz:"R2P (rotated pinch plane)" &
$PY honest $R/gifs/yaw_s43_fragile.gif x $Y:43:$R/pol/plans/R2P2Y_${Y}_43.npz:"R2P plan at dt = 0.05" $Y:43:$R/pol/plans/R2P2Y_${Y}_43.npz:"Same controls at dt/2":2 &
wait
$PY base $R/gifs/pusht_s7.gif x PushT2dHard:7:$R/e1/xfer_v2/us_7.npz:"R2P transfer only (P0)" PushT2dHard:7:$R/e1/polish/plans/v2_P2_PushT2dHard_7.npz:"R2P polished (P2)" PushT2dHard:7:$R/e1/polish/plans/clean_V14_PushT2dHard_7.npz:"Backbone (V14)"
