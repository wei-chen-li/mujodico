#!/bin/bash
# usage: hy_round.sh <model> <N> <seeds a-b> <kw json> <traj pattern> <out prefix>   (hybrid: batched ALPAS + 1 LS round + IPOPT top-8)
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python -u scripts/pop_round_alpas.py --model $1 --N $2 --seeds $3 --kw "$4" --traj "$5" \
  --K 32 --top 8 --rounds 1 --ipopt-top 1 --workers 12 --out $6 2>&1 | grep -E "RESULT|IPOPT re-solve|local search|rror"
