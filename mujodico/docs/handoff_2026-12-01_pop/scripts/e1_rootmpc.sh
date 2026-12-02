#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/scripts
/usr/bin/time -v /storage/ice1/5/3/gchou3/tap_sos_jax_paper/.venv/bin/python pop_root_mpc.py --model push_t_mj --N 28 --seeds 0:30 --out ../results/e1/root 2>&1 | grep -E 'BUILD|RESULT|Maximum res|Elapsed|Error|rror' | cut -c1-1500
