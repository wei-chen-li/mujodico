#!/bin/bash
# usage: spd_run.sh <label> <out.jsonl> [wvcp flags...]   solo, one task after another
SP=/tmp/claude-1000/-home-gchou-PycharmProjects-mujodico-main-dev-mujodico/9ca7e4b3-49a1-4858-9257-9f68499176c4/scratchpad
L=$1; O=$2; shift 2
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# deterministic XLA ops off by default (1.8x faster on fingers); DET=1 to reproduce runs bit-for-bit
if [ "${DET:-0}" = 1 ]; then export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"; fi
for ts in "PushSquareKnobTable 0:10" "PushBox2d 0:6" "FingersSphere2dRandomizedHardLong 0:24" "FingerCircularKnob 0"; do
  set -- $ts "${@:1}"
  T=$1; S=$2; shift 2
  .venv/bin/python $SP/wvcp.py $T $S $L $O --lazy --early --overlap 1 --ov-fallback --commit-final --save $SP/runs/SPD "$@" \
    >> $SP/runs/SPD/log_$L.txt 2>&1 < /dev/null
done
echo done >> $SP/runs/SPD/log_$L.txt
