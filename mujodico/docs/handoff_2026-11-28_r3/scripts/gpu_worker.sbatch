#!/bin/bash
#SBATCH -A gtisc -p coe-gpu --gres=gpu:h200:1 -c 8 --mem=64G -t 3:30:00 -J r3_g
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-28_r3/results/gpu/worker_%j.out
bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/pull_worker.sh /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-28_r3/results/gpu/queue.txt 2
