P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
source $P/../handoff_2026-11-30_speed/scripts/pace_env.sh 2>/dev/null
bash $P/scripts/auto/polish_e2e.sh W4A AllegroScrewdriverLift20H AllegroScrewdriverLift20H 0,1,2,3 tool
bash $P/scripts/auto/polish_e2e.sh W4A AllegroBrushSweepLift20H AllegroBrushSweepLift20 0,1,2,3 tool
bash $P/scripts/auto/polish_e2e.sh W4A AllegroSpatulaFlipLift20H AllegroSpatulaFlipLift20 0,1,2,3 tool
