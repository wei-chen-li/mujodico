#!/bin/bash
# keep rounding new E3 roots until the GPU E3 queue is done
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
for i in $(seq 1 40); do PAR=2 bash scripts/geo/e3_round.sh; grep -q "E3ROOT_DONE e3_cells_auto_d8" logs/geo/prior_swap_times.log && { PAR=2 bash scripts/geo/e3_round.sh; break; }; sleep 60; done
echo "E3ROUND_LOOP_DONE" >> logs/geo/prior_swap_times.log
