#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source .venv/bin/activate; source pace_env.sh >/dev/null
export LFV=next HFA=auto SCRIPT=../../handoff_2026-11-23_bench/scripts/plfv.py
H=mujodico/docs/handoff_2026-11-22
V="$(cat $H/results/vcycle/V14flags.txt) --ip-guard-tau 0.3 --handoff-from autosim"
bash mujodico/docs/handoff_2026-11-25_mech/scripts/vplfA.sh PushT2dHard 0:8 TW6 gateO.jsonl $V > mujodico/docs/handoff_2026-12-01_pop/logs/auto/tpush_W6.out 2>&1
echo "TPUSH_DONE W6" >> mujodico/docs/handoff_2026-12-01_pop/logs/auto/bench/done.log
