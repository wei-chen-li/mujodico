#!/bin/bash
SP=$(dirname $(readlink -f $0)); OUT=$SP/runs/tilt/wv.jsonl
WV=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts/wvcp.py
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
S2="--lazy --early --overlap 1 --ov-fallback --commit-final --inner all --stop-tol 0.001 --warm --inner-every 10 --iters-scale 0.5 --cap-escalate"
for T in AllegroBallTiltLarge AllegroBallTiltXLarge; do
  .venv/bin/python $WV $T 0:10 S2 $OUT $S2 --save $SP/runs/tilt/traj >> $SP/runs/tilt/log_$T.txt 2>&1 < /dev/null || echo "FAIL $T" >> $SP/runs/tilt/fail.txt
done
# one-shot two-start baseline (xp.py harness, x0-held init)
sed -i "s#runs/log_#runs/tilt/log_os_#" /dev/null
export INIT=hold
while IFS='|' read -r T R L J I; do
  .venv/bin/python mujodico/docs/handoff_2026-11-14/followup/scripts/xp.py "$T" "$R" "$L" "$J" "$I" $SP/runs/tilt/os.jsonl > $SP/runs/tilt/log_os_$T.txt 2>&1 < /dev/null || echo "FAIL os $T" >> $SP/runs/tilt/fail.txt
done < $SP/tilt_oneshot.txt
echo DONE > $SP/runs/tilt/done
