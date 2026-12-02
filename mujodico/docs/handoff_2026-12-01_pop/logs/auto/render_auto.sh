cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu
P=mujodico/docs/handoff_2026-12-01_pop; R=$P/results; G=$R/geo; A=$R/auto; PY=".venv/bin/python $P/scripts/geo/render_wrap.py"
$PY honest $G/gifs/auto_pen.gif x AllegroPenBoardLift20:3:$A/W4D_AllegroPenBoardLift20_3.npz:"Automated pipeline, no polish (s3)" AllegroPenBoardLift20:7:$A/W4D_AllegroPenBoardLift20_7.npz:"Automated pipeline, no polish (s7)" > $G/gifs/ra1.log 2>&1 &
$PY honest $G/gifs/auto_screwdriver.gif x AllegroScrewdriverLift20H:6:$A/W4D_AllegroScrewdriverLift20H_6.npz:"Automated transfer (s6, 0.015)" AllegroScrewdriverLift20H:6:$A/pol/plans/P2W4D_AllegroScrewdriverLift20H_6.npz:"+ backbone polish (s6, 0.0010)" > $G/gifs/ra3.log 2>&1 &
$PY honest $G/gifs/auto_stack_tool.gif x GripperCubeStack:3:$A/W5D_GripperCubeStack_3.npz:"Stack (s3) fails" AllegroSpatulaFlipT20H:1:$A/W7A_AllegroSpatulaFlipT20H_1.npz:"Spatula flip (s1) fails" > $G/gifs/ra4.log 2>&1 &
wait; echo "RENDER_DONE auto" >> $P/logs/auto/bench/done.log
