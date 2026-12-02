#!/bin/bash
#SBATCH -A gtisc -p ice-gpu -q pace-grade --gres=gpu:h200:1 -c 12 --mem=160G -t 8:00:00 -J stk_hold
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-29_pace/results/robust/logs/hold_%j.out
sleep 28700
