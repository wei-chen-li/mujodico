#!/bin/bash
# capsule: KSEED best plan per seed saved -> P2 polish (fpjmr quick --from-us, honest judge) on the GPU
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
.venv/bin/python $P/scripts/geo/kseed.py --task GripperCapsuleLift --plans "$P/results/geo/rnd_E5cap_s{seed}_plans.npz" --seeds $(seq -s, 0 19) --label KSCAP \
   --patches $P/results/geo/sec2d_GripperCapsuleLift.npz --out $P/results/geo/p0.jsonl --save-us $P/results/geo/us --fine 0 > $P/logs/geo/ks_KSCAP.log 2>&1
cd $P; bash scripts/geo/pol_geo.sh $(seq -s, 0 19) P2CAP GripperCapsuleLift --from-us $P/results/geo/us/KSCAP_GripperCapsuleLift_{seed}.npz > logs/geo/pol_P2CAP.log 2>&1
echo "P2_DONE P2CAP" >> logs/geo/prior_swap_times.log
