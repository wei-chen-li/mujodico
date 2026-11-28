#!/bin/bash
# E5 timing: WVCP S2 (recommended flags) and C1(+boost) on fingers-hard, back to back, nothing else of ours on the GPU.
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
F=$H/../handoff_2026-11-14/followup/scripts
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
T=${1:-FingersSphere2dRandomizedHardLong}; R=${2:-0:24}
.venv/bin/python $F/wvcp.py $T $R S2 $H/results/timing_wvcp${SUF}.jsonl --lazy --early --overlap 1 --ov-fallback --commit-final --inner all --stop-tol 0.001 --warm --inner-every 10 --iters-scale 0.5 --cap-escalate --best-phase --dyn-hess 0,0,0,0,0 > $H/results/logs/timing_wvcp_$T$SUF.txt 2>&1
.venv/bin/python $H/scripts/c1_accept.py $T $R R1c $H/results/timing_c1${SUF}.jsonl --mu0 1e-3 --qf-boost 10 --disc-mode none --start hybrid --disc-mumin 1e-2 > $H/results/logs/timing_c1_$T$SUF.txt 2>&1
