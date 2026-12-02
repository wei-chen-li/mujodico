#!/bin/bash
# E1 polish arms from XFER controls. usage: e1_polish.sh <xfer dir name> <tag> [arms: P1 P2 BASE]
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
S=$P/scripts; XD=$1; TAG=$2; shift 2
V14=$(cat /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22/results/vcycle/V14flags.txt)
hostname; nvidia-smi --query-gpu=name --format=csv,noheader
for arm in "$@"; do
  echo "== $arm start $(date +%T)"
  case $arm in
    P2) $S/vplf_e1.sh PushT2dHard 0:30 ${TAG}_P2 ${TAG}_P2.jsonl $V14 --from-us $P/results/e1/$XD/us_{seed}.npz;;
    P1) BASE="--warm none --lm 1 --mistrust 1 --dwell 10 --par-ls 1 --ro-every 2 --cycle 0" \
        $S/vplf_e1.sh PushT2dHard 0:30 ${TAG}_P1 ${TAG}_P1.jsonl --from-us $P/results/e1/$XD/us_{seed}.npz;;
    BASE) $S/vplf_e1.sh PushT2dHard 0:30 ${TAG}_V14 ${TAG}_V14.jsonl $V14;;
  esac
  echo "== $arm end $(date +%T)"
done
