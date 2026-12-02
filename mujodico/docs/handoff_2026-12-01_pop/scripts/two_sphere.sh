#!/bin/bash
# $1 seeds a-b, $2 tag, $3 yaw(true|false), $4 task
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
KW="{\"dmax\": 0.03, \"pad_dz\": 0.02, \"yaw\": $3}"
bash scripts/gpu_mroot.sh pinch_lift 15 $1 results/e2/ts_$2 --kw "$KW" > logs/ts_root_$2.log 2>&1
PAR=3 W=4 bash scripts/e2_round.sh pinch_lift 15 $1 results/e2/ts_$2 results/e2/tsr_$2 --K 32 --top 8 --sampler markov --kw "$KW"
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
a=${1%-*}; b=${1#*-}
for r in 0 1 2 3; do ch=$(seq -s, $((a+r)) 4 $b)
  .venv/bin/python $P/scripts/xfer_grip.py --task $4 --plans "$P/results/e2/tsr_$2_s{seed}_plans.npz" --seeds $ch --law honest --label TS$2 \
     --top 8 --out $P/results/e3/p0.jsonl --save-us $P/results/e3/us > $P/logs/p0_TS$2_$r.log 2>&1 &
done; wait
