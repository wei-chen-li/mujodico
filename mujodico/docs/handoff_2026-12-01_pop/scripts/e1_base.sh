#!/bin/bash
# E1 baseline: V14 backbone on PushT2dHard s0-29 (same node as the R2P arms)
S=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/scripts
F=$(cat /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22/results/vcycle/V14flags.txt)
nvidia-smi --query-gpu=name --format=csv,noheader; hostname
$S/vplf_e1.sh PushT2dHard 0:30 V14b base.jsonl $F
