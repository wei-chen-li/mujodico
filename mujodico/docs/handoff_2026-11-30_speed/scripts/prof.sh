#!/bin/bash
# usage: prof.sh <recipe: stack|lift|allegro> <cpu|gpu> [seed] [n_its] [margins] -- prof_iter.py under a recipe's patch env
# (stack = full_khclf.sh SHK0 env, lift = fpj_range.sh FPJMR env, allegro = allegro_abrrs.sh ABRFS env).  Extra VAR=val via env.
rec=$1; dev=$2; s=${3:-0}; n=${4:-30}; mg=${5:-0,2e-9}
R=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
cd $R; source $R/pace_env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_FLAGS="--xla_force_host_platform_device_count=16"   # as the real runs (--par-ls 1)
[ "$dev" = cpu ] && export JAX_PLATFORMS=cpu
case $rec in
  stack) T=GripperCubeStackSymH; export PB_CLEAN=1 STAGE2_FIX=1 STAGE2_SRC=last FCAP=0.5 FCAP_STAGE=2 STAGE2_SIM=1 \
           PLAN_MODEL=${PLAN_MODEL-GripperCubeStackSymHHeavy100} PLAN_STAGE=2 ROUND_MODE=ncorep ROUND_SPLIT=1 ROUND_G=0.001 ROUND_GJ=0 \
           BLUR_SCHED=1:320:100 HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1;;
  lift)  T=${TASK:-GripperCubeLift}; export PLAN_MODEL=${PLAN_MODEL-GripperCubeLiftM03} PLAN_STAGE=2 STAGE2_SIM=1 ROUND_MODE=ncorep \
           ROUND_SPLIT=1 ROUND_G=0.001 ROUND_GJ=0 BLUR_SCHED=1:320:100;;
  allegro) T=${TASK:-AllegroBarLiftH}; export SLACK_W=1e-3 SLACK_F=3 PLAN_MODEL=${PLAN_MODEL-AllegroBarLiftHHeavy100} \
           RAMP_MODEL=${RAMP_MODEL-AllegroBarLiftHHeavy10} FFM=0.05 PLAN_STAGE=2 BLUR_SCHED=1:160:100 STAGE2_SIM=1 RAMP_N=100 \
           HELD_SEL=5 HELD_ROBOT=1 HOLD_ROBOT=1 FEFF=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.4;;
esac
exec .venv/bin/python -u $R/mujodico/docs/handoff_2026-11-30_speed/scripts/prof_iter.py $T $s $n $mg
