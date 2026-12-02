#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
P=mujodico/docs/handoff_2026-12-01_pop
.venv/bin/python $P/scripts/xfer_grip.py --plans "$P/results/e2/rr2_N15_d03_s{seed}_plans.npz" --seeds 0,2 --law honest --label CHKreg --fine 0 --out $P/results/e3/chk.jsonl > $P/logs/chk_reg.log 2>&1 &
.venv/bin/python $P/scripts/xfer_grip.py --task GripperCubeLift --plans "$P/results/e3/witY_s{seed}.npz" --seeds 40,41,42,43 --law honest --label CHKwitY --out $P/results/e3/chk.jsonl > $P/logs/chk_witY.log 2>&1 &
wait
