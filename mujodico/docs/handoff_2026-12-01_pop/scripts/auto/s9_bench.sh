#!/bin/bash
# S9 gate lane: run a list of "ARM TASK:SEED" jobs (ARM = base -> auto_e2e.py, round -> auto_e2e_round.py) with P parallel
# processes on this node. usage: s9_bench.sh P LABELPREFIX job...   (job = arm,Task:seed)
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source pace_env.sh >/dev/null 2>&1
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 AUTO_WORKERS=${AUTO_WORKERS:-2} ABS_EXPAND=${ABS_EXPAND:-1}
P=mujodico/docs/handoff_2026-12-01_pop; NP=$1; L=$2; shift 2; mkdir -p $P/logs/auto/s9
run() { arm=${1%%,*}; ts=${1#*,}; tag=${ts/:/_}
  if [ $arm = base ]; then .venv/bin/python $P/scripts/auto/auto_e2e.py $ts --label ${L}_base --cand 256 --try 4 --top 2 > $P/logs/auto/s9/${L}_base_$tag.log 2>&1
  else .venv/bin/python $P/scripts/auto/auto_e2e_round.py $ts --label ${L}_round --cand ${RCAND:-8} --try 4 --top 2 > $P/logs/auto/s9/${L}_round_$tag.log 2>&1; fi
  echo "S9_DONE ${L}_$arm $ts $(date +%T)" >> $P/logs/auto/s9/done.log; }
export -f run; export P L
printf '%s\n' "$@" | xargs -P $NP -I{} bash -c 'run {}'
