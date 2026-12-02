#!/bin/bash
# IMPACT GPU runs (inside an salloc job via srun --overlap).  Usage: bash impact_gpu.sh smoke|planar|gate
# Launch: setsid nohup srun --jobid=J --overlap -n1 -N1 bash impact_gpu.sh smoke > ../logs/impact_gpu_smoke.log 2>&1 < /dev/null &
ROOT=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
cd $ROOT && source pace_env.sh
unset JAX_PLATFORMS
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
BL=$ROOT/mujodico/docs/handoff_2026-12-01_baselines
V=/storage/ice1/5/3/gchou3/ext_baselines/venvs/impact/bin/python
R="$V -u $BL/scripts/run_baseline.py --method impact"
nvidia-smi -L
case "$1" in
  smoke)
    OUT=$BL/results/impact_gpu_smoke.jsonl
    # three processes share the GPU (mem fraction 0.3 each)
    $R --task PushBox2d --seeds 0,1 --label impact_gpu_smoke --out $OUT --opt time_limit=1500 > $BL/logs/impact_gpu_smoke_box.log 2>&1 &
    ( $R --task PushT2dHard --seeds 0 --label impact_gpu_smoke --out $OUT --opt time_limit=1500
      $R --task GripperCubeLift --seeds 40 --label impact_gpu_smoke --out $OUT --opt time_limit=1500 ) > $BL/logs/impact_gpu_smoke_tg.log 2>&1 &
    $R --task FingersSphere2dRandomized --seeds 0,1 --label impact_gpu_smoke --out $OUT --opt time_limit=1500 > $BL/logs/impact_gpu_smoke_fingers.log 2>&1 &
    wait
    ;;
  planar) $R --suite planar_push --label impact_gpu --out $BL/results/impact_gpu.jsonl --opt time_limit=1500 ;;
  gate)   $R --suite gate --label impact_gpu --out $BL/results/impact_gpu.jsonl --opt time_limit=1500 ;;
esac
echo DONE $1
