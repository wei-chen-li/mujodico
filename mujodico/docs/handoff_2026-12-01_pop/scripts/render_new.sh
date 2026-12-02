#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export MUJOCO_GL=egl
P=mujodico/docs/handoff_2026-12-01_pop; R=$P/results; PY=".venv/bin/python $P/scripts/render_r2p.py"
A=GripperCubeLiftAligned; Y=GripperCubeLift; B=AllegroBBarLift20H
$PY honest $R/gifs/twosphere_yaw_s48.gif x "$Y:48:$R/e3/us/MKY32P0_${Y}_48.npz:Pad modeled as one sphere (dt/2):2" "$Y:48:$R/e3/us/TSY_${Y}_48.npz:Both pad spheres modeled (dt/2):2" &
$PY honest $R/gifs/twosphere_aligned_s5.gif x "$A:5:$R/pol/plans/ALJ_${A}_5.npz:Backbone (honest)" "$A:5:$R/e3/us/TSA_${A}_5.npz:R2P transfer only, two spheres" &
$PY honest $R/gifs/allegro_bar_s0.gif x "$B:0:mujodico/docs/handoff_2026-11-30_liftstack/results/gpu/alg/plans/BBJ_${B}_0.npz:Backbone (honest)" "$B:0:$R/e6/us/AP0T_${B}_0.npz:R2P (pinch model + ILC)" &
$PY honest $R/gifs/allegro_bar_s0_dt2.gif x "$B:0:$R/e6/us/AP0T_${B}_0.npz:R2P at dt" "$B:0:$R/e6/us/AP0T_${B}_0.npz:Same controls at dt/2:2" &
wait
