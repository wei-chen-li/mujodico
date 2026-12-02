#!/bin/bash
# Allegro bar lift, stored BB20N recipe, judge-only gate + TRUE_STEP; label BBJ
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source .venv/bin/activate; source pace_env.sh >/dev/null
for S in 0,1,2,3,4,5,6,7,8,9 10,11,12,13,14,15,16,17,18,19; do
  env TASK=AllegroBBarLift20H MEMFRAC=${MEMFRAC_ALG:-0.3} ITER_CAP=2000 JAX_PLATFORMS= TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap RESDIR=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_liftstack/results/gpu/alg bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts/fast.sh quick $S BBJ /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_allegro/scripts/tool_fast.sh FEFF=1 > /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_liftstack/results/gpu/logs/BBJ_${S%%,*}.out 2>&1 &
done; wait
