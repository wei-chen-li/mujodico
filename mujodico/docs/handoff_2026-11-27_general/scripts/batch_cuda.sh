#!/bin/bash
set -euo pipefail
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
source pace_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for attempt in $(seq 1 120); do if [ -e /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_general/results/READY ]; then break; fi; sleep 5; done
test -e /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_general/results/READY
exec .venv/bin/python /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_general/scripts/worker.py /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_general/results/cuda_queue.jsonl --device cuda --workers 1
