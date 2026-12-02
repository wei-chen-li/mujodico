#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
until [ $(ls results/e3/us/R2P0Y_GripperCubeLift_*.npz 2>/dev/null | wc -l) -ge 40 ] && ! pgrep -f "[e]3_p0Y.sh" >/dev/null; do sleep 30; done
bash scripts/pol.sh $(seq -s, 40 79) R2P2Y GripperCubeLift --from-us $P/results/e3/us/R2P0Y_GripperCubeLift_{seed}.npz > logs/pol_R2P2Y.log 2>&1
