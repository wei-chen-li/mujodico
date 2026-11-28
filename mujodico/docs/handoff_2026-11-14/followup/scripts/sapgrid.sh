#!/bin/bash
# NOTE: the MJX_SAP_PEEL / MJX_SAP_LS_FIXED / MJX_SAP_SMALL_NV switches were experiment-only and have been removed (2026-11-17).
# usage: sapgrid.sh <Task> ; runs SAP loop-structure variants (triton gemm on), prints ms/it + maxdiff vs baseline
SP=/tmp/claude-1000/-home-gchou-PycharmProjects-mujodico-main-dev-mujodico/9ca7e4b3-49a1-4858-9257-9f68499176c4/scratchpad
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; export XLA_PYTHON_CLIENT_PREALLOCATE=false
T=$1; shift
run() { echo "== $1"; env $2 NOSTOP=${NOSTOP:-1} FT_REF=$SP/ref_$T.npy WV_ARGS="--inner all --stop-tol 0.001 --warm" timeout 1500 .venv/bin/python $SP/flagtime.py $T '{}' 30 2>&1 | grep -E "ms/it|Error" | tail -1; }
run small16 "MJX_SAP_SMALL_NV=16"
run small16_peel10 "MJX_SAP_SMALL_NV=16 MJX_SAP_PEEL=10"
run small16_peel10_ls2 "MJX_SAP_SMALL_NV=16 MJX_SAP_PEEL=10 MJX_SAP_LS_FIXED=2"
run small16_peel10_ls2_cbuf "MJX_SAP_SMALL_NV=16 MJX_SAP_PEEL=10 MJX_SAP_LS_FIXED=2 XLA_FLAGS=--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,WHILE,CONDITIONAL"
