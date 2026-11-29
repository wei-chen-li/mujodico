#!/bin/bash
#SBATCH -A gtisc -p ice-bw-gpu --gres=gpu:1 -N1 -c 6 --mem=40G -t 8:00:00 -J r3_cbw
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-28_r3/results/cpu/worker_%j.out
bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/pull_worker.sh /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-28_r3/results/cpu/queue.txt 2
