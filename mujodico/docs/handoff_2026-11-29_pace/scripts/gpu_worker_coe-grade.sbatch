#!/bin/bash
#SBATCH -A gtisc -p coe-gpu -q coe-grade --gres=gpu:h200:1 -c 16 --mem=128G -t 6:00:00 -J p29_g
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/results/gpu/worker_%j.out
bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/scripts/qworker.sh /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/results/gpu/queue.txt 6
