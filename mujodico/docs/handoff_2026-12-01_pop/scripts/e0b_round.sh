#!/bin/bash
cd /storage/ice1/5/3/gchou3/tap_sos_jax_paper; export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
for it in 5 10 15 20 30 80; do .venv/bin/python contact_modes.py --model push_t --N 30 --traj $P/results/e0/e0b_push_t_it${it}_round.npz --workers 4 --budget 300 --out $P/results/e0/e0b_modes_it$it.json 2>&1 | grep RESULT | python3 -c "
import sys,json; r=json.loads(sys.stdin.read()[7:]); print('it $it final', round(r.get('final_cost',float('nan')),4), 't', round(r['total_s']))" & done; wait
