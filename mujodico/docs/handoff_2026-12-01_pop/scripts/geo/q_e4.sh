#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
while pgrep -f "bash scripts/geo/q_e1[c]" >/dev/null; do sleep 30; done
bash scripts/geo/ks.sh KS_auto_A auto_A 0-19 A
bash scripts/geo/ks.sh KS_auto_Y auto_Y 40-79 Y
