#!/bin/bash
SP=$(dirname $(readlink -f $0)); OUT=$SP/runs/pd/wv.jsonl
WV=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts/wvcp.py
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
S2="--lazy --early --overlap 1 --ov-fallback --commit-final --inner all --stop-tol 0.001 --warm --inner-every 10 --iters-scale 0.5 --cap-escalate"
for T in AllegroBallPalmDownSmall AllegroBallPalmDownLarge AllegroBallPalmDownXLarge; do
  .venv/bin/python $WV $T 0:10 S2ref $OUT $S2 --u-init ref --save $SP/runs/pd/traj >> $SP/runs/pd/log_$T.txt 2>&1 < /dev/null || echo "FAIL $T" >> $SP/runs/pd/fail.txt
done
.venv/bin/python $WV AllegroBallPalmDownSmall 0:10 S2zero $OUT $S2 --save $SP/runs/pd/traj >> $SP/runs/pd/log_zero.txt 2>&1 < /dev/null || echo "FAIL zero" >> $SP/runs/pd/fail.txt
export INIT=hold
while IFS='|' read -r T R L J I; do
  .venv/bin/python mujodico/docs/handoff_2026-11-14/followup/scripts/xp.py "$T" "$R" "$L" "$J" "$I" $SP/runs/pd/os.jsonl > $SP/runs/pd/log_os_$T.txt 2>&1 < /dev/null || echo "FAIL os $T" >> $SP/runs/pd/fail.txt
done < $SP/pd_oneshot.txt
echo DONE > $SP/runs/pd/done
