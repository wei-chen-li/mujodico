#!/bin/bash
# usage: run_plfv.sh <Task> <a:b> <label> <out.jsonl-name> [extra lfddp_v flags]
# V15 = vplf.sh BASE + default task class + V15flags; rows -> results/<out>, logs -> results/logs, plans -> results/plans
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-23_bench
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.25}   # hard cap (~4 GB): fail fast rather than crowd the other session
unset XLA_FLAGS; [ -n "$XLA_EXTRA" ] && export XLA_FLAGS="$XLA_EXTRA"   # 2026-11-30 opt-in (V100: --xla_gpu_autotune_level=0)
# 2026-11-24: OpenBLAS (jaxlib CPU LAPACK) threads busy-spin across the 16 CPU devices -> Allegro bwd 1.7 s vs 22 ms single-threaded
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
# PACE ICE: Gurobi token-server license, caches on /storage (home quota)
source /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/pace_env.sh
# RESDIR (default $H/results): where rows/logs/plans go; PACE: node-local /tmp while scratch is at its file quota
RES=${RESDIR:-/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/results}
mkdir -p $RES/logs $RES/plans
# 2026-11-26: A* is the default on the drivers that have it (LFV=bench|dump): class hand-off -> auto (HFA= to override)
case "$LFV" in bench|dump) HFA=${HFA-auto};; esac
T=$1; R=$2; L=$3; O=$4; shift 4
# 2026-11-26: census lines (STOP_FIRST=1) whose log already exists are skipped (a second queue may reach them later)
if [ "$STOP_FIRST" = 1 ] && [ -e $RES/logs/log_${L}_${T}_${R/:/-}.txt ]; then echo "skip $L $T $R"; exit 0; fi
BASE="--warm pip --warm-ip 80 --lm 1 --mistrust 1 --dwell 10 --par-ls 1 --ro-every 2 --cycle 2"
CLS="--mu0 1e-3 --handoff-from ${HFA:-incumbent}"
V15="$(cat $H/../handoff_2026-11-22/results/vcycle/V15flags.txt)"
# 2026-11-24: flags given on the job line override the fixed BASE / CLS / V15 ones (lfddp_v's opt() takes the FIRST
# occurrence, so a later duplicate would be ignored): drop "--flag value" pairs from the fixed set when the job line has --flag
FIXED=($BASE $CLS $V15); KEEP=()
i=0; while [ $i -lt ${#FIXED[@]} ]; do f=${FIXED[$i]}
  if [[ "$f" == --* ]] && [[ " $* " == *" $f "* ]]; then
    if [ $((i+1)) -lt ${#FIXED[@]} ] && [[ "${FIXED[$((i+1))]}" != --* ]]; then i=$((i+2)); else i=$((i+1)); fi; continue
  fi
  KEEP+=("$f"); i=$((i+1)); done
FFM=$FFM SAVE_DIR=$RES/plans .venv/bin/python /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/scripts/geo/plfv_geo.py $T $R $L $RES/$O "${KEEP[@]}" "$@" > $RES/logs/log_${L}_${T}_${R/:/-}.txt 2>&1
grep "^{" $RES/logs/log_${L}_${T}_${R/:/-}.txt | python3 -c "
import sys, json
n=0; ok=0
for l in sys.stdin:
    r = json.loads(l); n+=1; ok+=r['true_ok']
    print(r['label'], r['task'], r['seed'], 'OK  ' if r['true_ok'] else 'miss', round(r['true_goal'],4), r['reason'], 'cyc', r.get('cycles'), 'its', r['it']+r['ip_its'], 't', round(r['time'],1))
print('solved', ok, '/', n)
"
