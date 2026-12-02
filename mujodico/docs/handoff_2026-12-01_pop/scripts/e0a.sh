#!/bin/bash
# E0-a: reproduce contact_root + contact_modes for push_t / push_box N=30 (default x0) on the GPU node.
cd /storage/ice1/5/3/gchou3/tap_sos_jax_paper
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name,memory.used --format=csv
for m in push_t push_box; do
  /usr/bin/time -v .venv/bin/python paper_runs/contact_root.py --model $m --N 30 --cover merged --out $P/results/e0/${m}_N30 2>&1 | grep -E "RESULT|Maximum resident|Elapsed|Error|error" 
done
