#!/bin/bash
#SBATCH -A gtisc -p ice-gpu -q pace-grade --gres=gpu:h100:1 -c 8 --mem=120G -t 5:20:00 -J alg_gpu
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_allegro/results/gpu/hold_%j.out
# holds the allocation; work is launched into it with srun --overlap (see NOTES.md)
sleep 19000
