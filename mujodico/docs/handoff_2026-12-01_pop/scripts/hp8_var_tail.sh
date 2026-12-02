#!/bin/bash
# HP8 box rounding variants: XFER + P0 for Be1 / Bk128, then P2 / P1 for Be1 (same node, sequential)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd $P; source ../../../pace_env.sh
until grep -q "VAR Bk128 done" results/hp8/logs/var_B.out; do sleep 10; done
for TAG in Be1 Bk128; do
  JAX_PLATFORMS=cpu ../../../.venv/bin/python scripts/xfer_hp8.py --task PushBox2d --seeds 0:20 --frame body \
     --rnd results/hp8/rnd_$TAG/N16_s{seed}_plans.npz --out results/hp8/xfer_$TAG > results/hp8/logs/xfer_$TAG.log 2>&1
  echo "xfer $TAG end $(date +%T)"
done
bash scripts/hp8_polish.sh PushBox2d 0:20 Be1 P2 P1
echo "VARTAIL DONE $(date +%T)"
