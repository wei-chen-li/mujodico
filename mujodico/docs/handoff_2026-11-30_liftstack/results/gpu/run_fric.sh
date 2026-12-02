#!/bin/bash
# phase C: FRIC on the cube lift (fpjmr recipe, quick) under the law given by $LAW (e.g. "TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap").
# F0 = FRIC with rho 1e-9 (r present, bound = floor 1 mN): control for the IP-path effect of adding r.
# usage: LAW="..." SEEDS=0,...,19 TAG=S run_fric.sh   -> labels FB<TAG> (driver copy, no FRIC), F25<TAG>, F50<TAG>, F1<TAG>
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source .venv/bin/activate; source pace_env.sh >/dev/null
for a in "FB:0" "F0:1e-9" "F25:0.25" "F50:0.5" "F1:1"; do
  lab=${a%%:*}$TAG; rho=${a##*:}
  E="TASK=GripperCubeLift JAX_PLATFORMS= MEMFRAC=0.2 $LAW RESDIR=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_liftstack/results/gpu/fric"
  X="LFV=dumpfric"; [ "$rho" != 0 ] && X="$X FRIC_RHO=$rho"
  env $E bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts/fast.sh quick $SEEDS $lab /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts/fpjmr.sh $X > /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_liftstack/results/gpu/logs/$lab.out 2>&1 &
done; wait
