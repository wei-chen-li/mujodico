#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
KW='{"obj": "sdriver", "dtip": 0.01}'
bash scripts/gpu_mroot.sh pinch_allegro 18 0-19 results/e2/sd5 --kw "$KW" > logs/sd5_root.log 2>&1
PAR=3 W=4 bash scripts/e2_round.sh pinch_allegro 18 0-19 results/e2/sd5 results/e2/sdr5 --K 32 --top 8 --sampler markov --kw "$KW"
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
for ch in 0,4,8,12,16 1,5,9,13,17 2,6,10,14,18 3,7,11,15,19; do
  .venv/bin/python $P/scripts/xfer_allegro.py --task AllegroScrewdriverLift20H --plans "$P/results/e2/sdr5_s{seed}_plans.npz" --seeds $ch --top 4 --track 3 --ilc 2 \
     --label SDP0T5 --out $P/results/e6/p0.jsonl --save-us $P/results/e6/us > $P/logs/sd5_p0_${ch%%,*}.log 2>&1 &
done; wait
