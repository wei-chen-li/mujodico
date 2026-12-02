#!/bin/bash
#SBATCH -A gtisc -p coe-gpu -q coe-ice --gres=gpu:1 -c 6 --mem=100G -t 1:45:00 -J alg_gpu
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_allegro/results/gpu/hold_%j.out
# holds the allocation; work is launched into it with srun --overlap (see NOTES.md)
sleep 6200
