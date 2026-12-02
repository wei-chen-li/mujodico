#!/bin/bash
# gate GN2 under the JUDGE-ONLY gate (TGATE_SCOPE=true) + TRUE_STEP=sap; label GN2LJ
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source .venv/bin/activate; source pace_env.sh >/dev/null
export TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap EXTRA="--ip-guard-tau 0.3 --handoff-from autosim"
bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/gateN.sh GN2LJ > /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_liftstack/results/gpu/logs/gateJ.out 2>&1
