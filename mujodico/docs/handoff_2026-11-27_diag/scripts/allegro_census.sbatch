#!/bin/bash
#SBATCH -A gtisc -p coe-gpu --gres=gpu:h200:1 -c 8 --mem=64G -t 4:00:00 -J diag_alg
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_diag/results/allegro/census_%j.out
# Item 4 (2026-11-27 diag): AllegroBarLift first-exploration census (STOP_FIRST), A* flags as ABa, seeds 0-9 per arm, one compile per arm
for v in $(env | grep -o "^SLURM_[A-Z_]*" | grep -v "^SLURM_CONF$\|^SLURM_JOB_ID$"); do :; done
S=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_diag/../handoff_2026-11-25_mech/scripts
COMMON="LFV=dump DUMP_KINDS=ip STOP_FIRST=1 STOP_FIRST_MULTI=1 MEMFRAC=0.6 SEEDS=0,1,2,3,4,5,6,7,8,9 RESDIR=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_diag/results/allegro"
FL="--ip-guard 1 --ip-cap-first 160 --handoff-from auto"
for arm in "AB0:" "ABH10:PLAN_MODEL=AllegroBarLiftHeavy10" "ABH100:PLAN_MODEL=AllegroBarLiftHeavy100" "ABH100F5:PLAN_MODEL=AllegroBarLiftHeavy100 FFM=0.05"; do
  L=${arm%%:*}; E=${arm#*:}
  echo "$(date +%H:%M) start $L"
  env $COMMON $E DUMP=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-27_diag/results/allegro/${L}_{seed}.pkl bash $S/run_dump.sh AllegroBarLift 0:10 $L census.jsonl $FL
  echo "$(date +%H:%M) done $L"
done
