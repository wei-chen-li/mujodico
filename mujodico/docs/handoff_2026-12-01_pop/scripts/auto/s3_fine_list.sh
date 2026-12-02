#!/bin/bash
# S3: dt/2 checks; args: LABEL:TASK:SEEDS[:DIR] ...  -> results/auto/s3pol/fine.jsonl
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
P=mujodico/docs/handoff_2026-12-01_pop; O=$P/results/auto/s3pol/fine.jsonl
for it in "$@"; do IFS=: read L T S D <<< "$it"; .venv/bin/python $P/scripts/auto/s3_fine.py $L $T $S $D 2>/dev/null | grep "^{" >> $O & done; wait
