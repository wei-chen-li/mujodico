#!/bin/bash
# E0-b: cover probe on M1a two-sphere (dmax 0.03, pad_dz 0.02), Aligned s0-19; covers raw then supp (sequential, one GPU)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
KW='{"dmax": 0.03, "pad_dz": 0.02, "yaw": false}'
for C in ${COVERS:-raw supp}; do
  bash scripts/gpu_mroot.sh pinch_lift 15 0-19 results/geo/e0b_$C --kw "$KW" --cover $C > logs/geo/e0b_root_$C.log 2>&1
done
