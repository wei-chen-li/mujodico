#!/bin/bash
# old-example gate GN2 (V14 flags + --ip-guard-tau 0.3 --handoff-from autosim) under the fixed law; label GN2LS (rows -> handoff_2026-11-22/results/vcycle/gateO.jsonl)
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source .venv/bin/activate; source pace_env.sh >/dev/null
export TGATE=0.5 TRUE_STEP=sap EXTRA="--ip-guard-tau 0.3 --handoff-from autosim"
bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/gateN.sh GN2LS > /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_liftstack/results/gpu/logs/gate.out 2>&1
