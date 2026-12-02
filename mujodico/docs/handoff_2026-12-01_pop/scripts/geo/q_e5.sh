#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
while pgrep -f "bash scripts/geo/q_e1[d]" >/dev/null; do sleep 30; done
bash scripts/geo/e5_planb.sh GripperTallBoxLift tall 0-19 E5tall
bash scripts/geo/e5_planb.sh GripperCapsuleLift cap 0-19 E5cap
