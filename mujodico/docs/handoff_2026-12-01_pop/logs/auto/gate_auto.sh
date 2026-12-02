#!/bin/bash
# W6: old-task regression = the pipeline's final stage (backbone) under today's code; base law (as stored GN2 114/114)
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source .venv/bin/activate; source pace_env.sh >/dev/null
export EXTRA="--ip-guard-tau 0.3 --handoff-from autosim"
bash mujodico/docs/handoff_2026-11-25_mech/scripts/gateN.sh GN2W6 > mujodico/docs/handoff_2026-12-01_pop/logs/auto/gate_W6.out 2>&1
echo "GATE_DONE W6" >> mujodico/docs/handoff_2026-12-01_pop/logs/auto/bench/done.log
