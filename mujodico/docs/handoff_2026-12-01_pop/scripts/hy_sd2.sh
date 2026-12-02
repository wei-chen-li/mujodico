#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python -u scripts/pop_round_alpas.py --model pinch_allegro --N 15 --seeds 0-19 --kw '{"obj":"sdriver"}' \
  --traj 'results/e2/sd2_s{seed}_round.npz' --K 32 --top 8 --rounds 3 --max-iters 2000 --ipopt-top 1 --workers 12 --out results/e2/hy2_sd 2>&1 | grep -E "RESULT|IPOPT re-solve|local search|rror"
