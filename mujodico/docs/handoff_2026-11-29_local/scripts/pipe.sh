#!/bin/bash
# Two-phase stack pipeline (2026-11-29 local, fallback 5c), one seed:
#   A) KHCLF first-exploration census (heavy x100 stage 1, last-iterate switch, fixes): its hand-off controls (last 'ip' Uro)
#      -> results/cpu/handoff/HO_<seed>.npz   (skipped if the census dump CS_KHCLF_<seed>.pkl exists)
#   B) full solve restarted from them (--from-us) on GripperCubeStackSymH (yaw mod 90 + held goal + robot rest + held
#      selection) with servo-force effort FEFF=1 (all actuators)  -> label ${LAB:-PIPE}, rows c.jsonl
# usage: pipe.sh <seed> [extra env for phase B as VAR=val ...]
s=$1; shift
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
L=$D/mujodico/docs/handoff_2026-11-29_local; R=$L/results/cpu
cd $D
[ -e $R/CS_KHCLF_$s.pkl ] || bash $L/scripts/census_khclf.sh $s CS_KHCLF
.venv/bin/python - <<EOF
import pickle, numpy as np
recs = pickle.load(open('$R/CS_KHCLF_$s.pkl', 'rb')); first = []
for r in recs:
  if r['kind'] != 'ip' or (first and r['it'] < first[-1]['it']): break
  first.append(r)
np.savez('$R/handoff/HO_$s.npz', us=np.asarray(first[-1]['Uro'])[:, :8]); print('pipe: hand-off of seed $s at it', first[-1]['it'])
EOF
if [ "$ONLY_CARRY" = 1 ]; then
  cls=$(JAX_PLATFORMS=cpu .venv/bin/python mujodico/docs/handoff_2026-11-28_fixes/scripts/census_ro.py $R CS_KHCLF GripperCubeStack $s:$((s+1)) 2>&1 | grep -o "it [0-9]* [A-Z-]*" | awk '{print $3}')
  echo "pipe: seed $s hand-off class $cls"; [ "$cls" = CARRY ] || exit 0
fi
XFLAGS="--from-us $R/handoff/HO_{seed}.npz" TASK=GripperCubeStackSymH bash $L/scripts/full_khclf.sh $s ${LAB:-PIPE} \
  HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 PLAN_MODEL=GripperCubeStackSymHHeavy100 FEFF=${FEFF-1} "$@"
