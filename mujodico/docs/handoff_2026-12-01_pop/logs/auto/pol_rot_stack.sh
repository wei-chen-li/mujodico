P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
export POL_EXTRA="PLAN_MODEL=GripperCubeStack"   # plan on the task's own model (no hand-made planning variant)
bash $P/scripts/auto/polish_e2e.sh ROT GripperCubeStack GripperCubeStack 0,3,4 grip
