#!/bin/bash
# usage: chain_stack.sh <seed> [K=2] -- proposals P1 + P2 on the cube stack, from scratch:
#   SHK0 = KHCLF recipe on GripperCubeStackSymH (held + yaw-mod-90 goal, robot rest, held selection), no FEFF;
#          also dumps the first-exploration iterates (DUMP_KINDS=ip) so the hand-off can be classified (census_ro.py)
#   SHK<k> (k = 1..K) = full solve restarted from SHK<k-1>'s plan (--from-us), FU2 settings (+FEFF=1); stops early once
#          a stage solves or does not improve (fixed point).
s=$1; K=${2:-2}
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; L=$D/mujodico/docs/handoff_2026-11-29_local/scripts; R=$D/mujodico/docs/handoff_2026-11-29_pace/results/cpu
T=GripperCubeStackSymH; FL="HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 PLAN_MODEL=GripperCubeStackSymHHeavy100 RESDIR=$R"
row() { grep "^{" $R/logs/log_$1_${T}_$s-$((s+1)).txt 2>/dev/null | tail -1 | python3 -c "import sys,json; r=json.loads(sys.stdin.read()); print(int(r['true_ok']), r['true_goal'])"; }
TASK=$T bash $L/full_khclf.sh $s SHK0 $FL DUMP_KINDS=ip DUMP=$R/SHK0_$s.pkl
for k in $(seq 1 $K); do
  p=SHK$((k-1)); read ok v <<< "$(row $p)"; echo "chain s$s $p ok=$ok v=$v"
  [ -e $R/plans/${p}_${T}_$s.npz ] && [ "$ok" = 0 ] || exit 0
  if [ $k -ge 2 ]; then read ok2 v2 <<< "$(row SHK$((k-2)))"; python3 -c "import sys; sys.exit(0 if $v < 0.98*$v2 else 1)" || exit 0; fi
  XFLAGS="--from-us $R/plans/${p}_${T}_{seed}.npz" TASK=$T bash $L/full_khclf.sh $s SHK$k $FL FEFF=1
done
