#!/bin/bash
# S1 merged-pipeline gate: auto_e2e.py with CURRENT defaults, AUTO_SOLVER=$SOLVER, ABS_EXPAND=1, 4 seeds at a time,
# AUTO_WORKERS=2 (<= 8 cores per node).  usage: SOLVER=hybrid|ipopt s1_gate4.sh LABEL TASK:SEEDS TASK:SEEDS ...
#   (SEEDS = comma list; each TASK:SEEDS group runs in waves of 4)
P=mujodico/docs/handoff_2026-12-01_pop; cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
source pace_env.sh >/dev/null 2>&1; export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 AUTO_SOLVER=$SOLVER ABS_EXPAND=1 AUTO_WORKERS=2
[ "$SOLVER" = ipopt ] && export JAX_PLATFORMS=cpu; [ "$SOLVER" = hybrid ] && export JAX_PLATFORMS=cuda,cpu
L=$1; shift; mkdir -p $P/logs/auto/bench
for grp in "$@"; do
  TK=${grp%%:*}; SEEDS=(${grp#*:}); SEEDS=(${SEEDS//,/ }); i=0
  while [ $i -lt ${#SEEDS[@]} ]; do
    for s in "${SEEDS[@]:$i:4}"; do
      .venv/bin/python $P/scripts/auto/auto_e2e.py $TK:$s --label $L --cand 256 --try 4 --top 2 > $P/logs/auto/bench/${L}_${TK}_$s.log 2>&1 &
    done; wait; i=$((i+4))
  done
  echo "BENCH_DONE $L $grp" >> $P/logs/auto/bench/done.log
done
