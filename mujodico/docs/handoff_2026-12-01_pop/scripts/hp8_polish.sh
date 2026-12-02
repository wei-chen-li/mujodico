#!/bin/bash
# HP8 polish arms + paired backbone on one node, sequential (clean timing). usage: hp8_polish.sh <Task> <a:b> <tag> [arms: P2 P1 BASE]
# P2 = V14 recipe --from-us (lfddp_v.py, as E1); P1 = LFDDP only from the XFER controls; BASE = V14 from scratch. Judge: base law.
P=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop
S=$P/scripts; T=$1; R=$2; TAG=$3; shift 3
V14=$(cat /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22/results/vcycle/V14flags.txt)
unset TGATE TGATE_SCOPE TRUE_STEP PROX_RHO
hostname; nvidia-smi --query-gpu=name --format=csv,noheader
for arm in "$@"; do
  echo "== $T $arm start $(date +%T)"
  case $arm in
    P2) $S/vplf_hp8p.sh $T $R ${TAG}_P2 ${TAG}_P2.jsonl $V14 --from-us $P/results/hp8/xfer_$TAG/us_{seed}.npz;;
    P1) BASE="--warm none --lm 1 --mistrust 1 --dwell 10 --par-ls 1 --ro-every 2 --cycle 0" \
        $S/vplf_hp8p.sh $T $R ${TAG}_P1 ${TAG}_P1.jsonl --from-us $P/results/hp8/xfer_$TAG/us_{seed}.npz;;
    BASE) $S/vplf_hp8p.sh $T $R ${TAG}_V14 ${TAG}_V14.jsonl $V14;;
  esac | tail -1
  echo "== $T $arm end $(date +%T)"
done
