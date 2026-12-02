#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
until [ $(ls results/e2/mk16_N15_d03_s*_plans.npz 2>/dev/null | wc -l) -ge 20 ]; do sleep 20; done
bash scripts/e3_p0.sh mk16_N15_d03 MKP0
