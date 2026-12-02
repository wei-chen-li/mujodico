#!/bin/bash
#SBATCH -A gtisc -p coe-gpu -q coe-grade --gres=gpu:h200:1 -c 16 --mem=160G -t 8:00:00 -J tools_g
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_tools/results/gpu/worker_%j.out
bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/scripts/qworker.sh /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_tools/results/gpu/queue.txt 6
