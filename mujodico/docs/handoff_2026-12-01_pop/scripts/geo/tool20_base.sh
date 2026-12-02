#!/bin/bash
# paired honest backbone on the dt-0.02 tool lifts (tool_fast_geo = tool_fast with geo_tasks registered), s0-9
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
F=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts
for x in "AllegroPenBoardLift20H PEN20J" "AllegroBrushSweepLift20H BR20J" "AllegroSpatulaFlipLift20H SP20J"; do set -- $x
  env TASK=$1 MEMFRAC=0.25 ITER_CAP=2000 JAX_PLATFORMS= TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap \
    bash $F/fast.sh quick $(seq -s, 0 9) $2 $P/scripts/geo/tool_fast_geo.sh FEFF=1 RESDIR=$P/results/geo/pol > $P/logs/geo/tb_$2.log 2>&1 &
done; wait
echo "BASE_DONE tools20" >> $P/logs/geo/prior_swap_times.log
