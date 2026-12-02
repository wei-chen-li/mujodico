#!/bin/bash
# W8: LP-prior plans (rnd_sa1m_Y) through the same KSEED transfer with robust selection as the POP-prior plans (KSR_auto_Y)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; G=$P/results/geo
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu
for r in 0 1 2 3 4 5 6 7; do .venv/bin/python $P/scripts/geo/kseed.py --task GripperCubeLift --plans "$G/rnd_sa1m_Y_s{seed}_plans.npz" --seeds $(seq -s, $((40+r)) 8 79) --label KSR_sa1m_Y --select robust --fine 2 --out $G/p0.jsonl > $P/logs/auto/w8_ks_$r.log 2>&1 & done; wait
echo "W8_DONE KSR_sa1m_Y" >> $P/logs/auto/bench/done.log
