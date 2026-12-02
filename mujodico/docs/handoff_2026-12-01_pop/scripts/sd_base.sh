#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
A=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_allegro/scripts
F=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts
env TASK=AllegroScrewdriverLift20H MEMFRAC=0.3 ITER_CAP=2000 JAX_PLATFORMS= TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap \
  bash $F/fast.sh quick $(seq -s, 0 19) SDJ $A/tool_fast.sh FEFF=1 RESDIR=$P/results/pol
