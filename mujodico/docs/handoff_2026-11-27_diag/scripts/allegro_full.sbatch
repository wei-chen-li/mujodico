#!/bin/bash
#SBATCH -A gtisc -p coe-gpu --gres=gpu:h200:1 -c 8 --mem=64G -t 4:00:00 -J diag_algF
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_diag/results/allegro_full/full_%j.out
# Item 4 follow-up (2026-11-27 diag): AllegroBarLift FULL solves with an immovable (x100) planning bar in the first 160
# iterations of the first exploration only (PLAN_STAGE=2 marker model of BLUR_SCHED; no ROUND_* -> no normal blur), then the
# run's own model (STAGE2_SIM: from the rollout of the stage-1 controls); true bar everywhere else.  A* flags as ABa.
S=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_diag/../handoff_2026-11-25_mech/scripts
COMMON="LFV=dumprp MEMFRAC=0.6 SEEDS=0,1,2,3,4,5,6,7,8,9 RESDIR=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_diag/results/allegro_full PLAN_MODEL=AllegroBarLiftHeavy100 PLAN_STAGE=2 BLUR_SCHED=1:160:100 STAGE2_SIM=1"
FL="--ip-guard 1 --ip-cap-first 170 --handoff-from auto"
for arm in "ABSF5:FFM=0.05" "ABS:"; do
  L=${arm%%:*}; E=${arm#*:}
  echo "$(date +%H:%M) start $L"
  env $COMMON $E bash $S/run_dump.sh AllegroBarLift 0:10 $L full.jsonl $FL
  echo "$(date +%H:%M) done $L"
done
