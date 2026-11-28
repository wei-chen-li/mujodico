#!/bin/bash
#SBATCH -A gtisc -p coe-gpu --gres=gpu:h200:1 -c 8 --mem=64G -t 3:00:00 -J fx_gw
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-28_fixes/results/gpu2/worker_%j.out
bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/pull_worker.sh /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-28_fixes/results/gpu2/queue.txt 1
