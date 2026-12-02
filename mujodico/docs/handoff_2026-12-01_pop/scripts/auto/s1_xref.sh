#!/bin/bash
# S1 reference without ALPAS (IPOPT cold + CasADi expand) on a CPU node: pen s0-7 (no interleave), screwdriver s0-7.
P=mujodico/docs/handoff_2026-12-01_pop; cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
source pace_env.sh >/dev/null 2>&1; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 OBJPATH_COST=length ABS_RBOUND=0 S1_FT=cold
run() { L=$1; TK=$2; shift 2; for s in "$@"; do .venv/bin/python $P/scripts/auto/auto_e2e_alpas.py $TK:$s --label $L --cand 256 --try 4 --top 2 > $P/logs/auto/bench/${L}_${TK}_$s.log 2>&1 & done; wait; }
AUTO_INTERLEAVE=0 run S1X_W4E AllegroPenBoardLift20 0 1 2 3 4 5 6 7
run S1X_ILV3 AllegroScrewdriverLift20H 0 1 2 3 4 5 6 7
echo "BENCH_DONE S1X" >> $P/logs/auto/bench/done.log
