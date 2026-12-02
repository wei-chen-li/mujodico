#!/bin/bash
# E6: Plan B front end (CPU part of this allocation) -> P2 polish from the KSEED controls + paired V14 baseline, base law
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
TK=FingersSphere2dRandomizedHard
for r in 0 1 2 3; do JAX_PLATFORMS=cpu .venv/bin/python $P/scripts/geo/fingers_planb.py --task $TK --seeds $((r*6))-$((r*6+5)) --label F6 \
   --out $P/results/geo/p0_f6.jsonl --save-us $P/results/geo/us > $P/logs/geo/f6_$r.log 2>&1 & done; wait
echo "P0_DONE F6" >> $P/logs/geo/prior_swap_times.log
bash $P/scripts/geo/vplf_geo.sh $TK 0:24 F6P2 f6.jsonl --from-us $P/results/geo/us/F6_${TK}_{seed}.npz > $P/logs/geo/f6p2.out 2>&1 &
bash $P/scripts/geo/vplf_geo.sh $TK 0:24 F6BASE f6.jsonl > $P/logs/geo/f6base.out 2>&1 &
wait
echo "P2_DONE F6" >> $P/logs/geo/prior_swap_times.log
