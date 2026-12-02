#!/bin/bash
# HP8 tail: wait for both front ends, XFER (body frame, f64, top 4 plans per seed) for B and T, zero controls for seeds
# without a plan, then (no other job of mine on the node) polish arms + paired V14 backbone, sequential.
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd $P; source ../../../pace_env.sh
until grep -q "front B done" results/hp8/logs/front_B.out && grep -q "front T done" results/hp8/logs/front_T.out; do sleep 20; done
xf() {  # task tag N a b H
  echo "xfer $2 start $(date +%T)"
  JAX_PLATFORMS=cpu ../../../.venv/bin/python scripts/xfer_hp8.py --task $1 --seeds $4:$5 --frame body \
     --rnd results/hp8/rnd_$2/N$3_s{seed}_plans.npz --out results/hp8/xfer_$2 > results/hp8/logs/xfer_$2.log 2>&1
  for s in $(seq $4 $(($5-1))); do [ -f results/hp8/xfer_$2/us_$s.npz ] || ../../../.venv/bin/python -c "import numpy as np; np.savez('results/hp8/xfer_$2/us_$s.npz', us=np.zeros(($6,2)))"; done
  echo "xfer $2 end $(date +%T)"
}
xf PushBox2d B 16 0 20 80
xf PushT2d T 20 0 18 100
bash scripts/hp8_polish.sh PushBox2d 0:20 B BASE P2 P1
bash scripts/hp8_polish.sh PushT2d 0:18 T BASE P2 P1
echo "TAIL DONE $(date +%T)"
