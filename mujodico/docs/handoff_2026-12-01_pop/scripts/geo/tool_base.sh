#!/bin/bash
# paired honest backbone on the Allegro tool lifts (tool_fast FEFF=1 quick), seeds 0-9 (GPU time)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
A=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_allegro/scripts
F=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts
for x in "AllegroPenBoardLiftH PENJ" "AllegroBrushSweepLiftH BRJ" "AllegroSpatulaFlipLiftH SPJ"; do set -- $x
  env TASK=$1 MEMFRAC=0.28 ITER_CAP=2000 JAX_PLATFORMS= TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap \
    bash $F/fast.sh quick $(seq -s, 0 9) $2 $A/tool_fast.sh FEFF=1 RESDIR=$P/results/geo/pol > $P/logs/geo/tb_$2.log 2>&1 &
done; wait
echo "BASE_DONE tools" >> $P/logs/geo/prior_swap_times.log
