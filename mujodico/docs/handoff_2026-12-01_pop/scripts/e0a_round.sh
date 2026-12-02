#!/bin/bash
cd /storage/ice1/5/3/gchou3/tap_sos_jax_paper
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
m=$1
/usr/bin/time -v .venv/bin/python contact_modes.py --model $m --N 30 --traj /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/results/e0/${m}_N30_round.npz --workers 8 --budget 300 --out /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/results/e0/${m}_N30_modes.json 2>&1 | grep -E "RESULT|base:|round|Elapsed|Maximum"
