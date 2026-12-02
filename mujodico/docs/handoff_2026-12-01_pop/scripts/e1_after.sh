#!/bin/bash
# after the clean baseline: v1 P2 + P1 again without competing jobs (timing), tag v1c
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
until grep -q "== BASE end" $P/logs/e1/final.log; do sleep 20; done
bash $P/scripts/e1_polish.sh xfer_v1 v1c P2 P1
