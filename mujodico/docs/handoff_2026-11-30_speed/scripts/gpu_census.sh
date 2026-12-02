#!/bin/bash
# after the GPU profile chain: stack census seed 14 on the GPU (X5, export on, own caches) + py-spy once iterating
T=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed
while pgrep -f "[p]rof_iter.py" > /dev/null; do sleep 20; done
O=$T/results/export_test; C=/tmp/$USER/xgpu_$$; mkdir -p $C
bash $T/scripts/spy_when_iterating.sh "[p]lfv_dump.py GripperCubeStackSymH 14:15 X5" $T/results/prof/spy_X5_gpu 180 > $T/results/prof/spy_X5.out 2>&1 &
t0=$(date +%s)
env JAX_PLATFORMS= IPPAS_JAX_CACHE=$C/xla EXPORT_DIR=$C/export RESDIR=$O TASK=GripperCubeStackSymH \
  bash $T/scripts/fast.sh census 14 X5 full_khclf.sh HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 PLAN_MODEL=GripperCubeStackSymHHeavy100 JAX_PLATFORMS= MEMFRAC=0.3 > $O/X5.out 2>&1
echo "X5(gpu) wall $(( $(date +%s) - t0 )) s | $(grep -h STOPFIRST $O/logs/log_X5_*.txt | cut -c1-200)" >> $O/summary.txt
wait
