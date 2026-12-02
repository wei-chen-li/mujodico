#!/bin/bash
# usage: export_test.sh <seed> -- EXPORT_PATCHED correctness + startup test on the stack census line (CPU, 6 pinned cores each).
#  X1: export ON, cold XLA cache + cold export (writes both)      X2: export OFF (today), warm XLA cache
#  X3: export ON, warm XLA + warm export                          X4: export ON, warm export, COLD XLA cache (= a new node)
# Outcome lines (STOPFIRST r_inc / ip_its) must be identical; wall time difference = startup.
s=${1:-14}
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs
F=$D/handoff_2026-11-30_speed/scripts/fast.sh; O=$D/handoff_2026-11-30_speed/results/export_test; mkdir -p $O
CPUS=($(python3 -c 'import os; print(" ".join(map(str, sorted(os.sched_getaffinity(0)))))'))
sl() { local IFS=,; echo "${CPUS[*]:$(( $1 * 6 )):6}"; }
C=/tmp/$USER/xtest_$$; mkdir -p $C/xla1 $C/xla4 $C/export
run() {  # label cores xla_cache export_patched
  local t0=$(date +%s)
  taskset -c $2 env IPPAS_JAX_CACHE=$3 EXPORT_DIR=$C/export EXPORT_PATCHED=$4 TASK=GripperCubeStackSymH RESDIR=$O \
    bash $F census $s $1 full_khclf.sh HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 PLAN_MODEL=GripperCubeStackSymHHeavy100 > $O/$1.out 2>&1
  echo "$1 wall $(( $(date +%s) - t0 )) s | $(grep -h STOPFIRST $O/logs/log_$1_*.txt | cut -c1-200)" >> $O/summary.txt
}
run X1 $(sl 0) $C/xla1 1
run X2 $(sl 1) $C/xla1 0 &
run X3 $(sl 2) $C/xla1 1 &
run X4 $(sl 3) $C/xla4 1 &
wait
ls -R $C/export | head; du -sh $C/export $C/xla1; find $C/xla1 -type f | wc -l
