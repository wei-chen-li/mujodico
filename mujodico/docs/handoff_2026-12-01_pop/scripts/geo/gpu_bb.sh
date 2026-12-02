#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
bash scripts/geo/pol_geo.sh $(seq -s, 0 19) BBCAP GripperCapsuleLift > logs/geo/bb_cap.log 2>&1
bash scripts/geo/pol_geo.sh $(seq -s, 0 19) BBTALL GripperTallBoxLift > logs/geo/bb_tall.log 2>&1
