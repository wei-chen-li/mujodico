#!/bin/bash
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop; cd $P
while pgrep -f "bash scripts/geo/q_e1[b]" >/dev/null; do sleep 30; done
D=scripts/geo/prior_swap.sh; PY=/storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python
bash $D supp_A results/geo/e0b_supp 0-19 A
while [ $(ls results/geo/e0c_mrg_A_s*_round.npz 2>/dev/null | wc -l) -lt 20 ]; do sleep 30; done
JAX_PLATFORMS=cpu $PY scripts/geo/merge_prior.py --in results/geo/e0c_mrg_A --out results/geo/e0c_map_A --seeds 0-19 --kw '{"dmax": 0.03, "pad_dz": 0.02}'
bash $D mrg_A results/geo/e0c_map_A 0-19 A
bash $D sa1d_A results/geo/sa1d_A 0-19 A
bash $D sa1d_Y results/geo/sa1d_Y 40-79 Y
