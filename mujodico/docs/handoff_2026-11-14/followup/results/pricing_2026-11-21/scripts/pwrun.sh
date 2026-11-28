#!/bin/bash
# usage: pwrun.sh <cpus> <Task> <seeds> <label> <out> [keys...]  -> prints per-seed rows
SP=$(dirname $(readlink -f $0)); C=$1; shift
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu IPPAS_JAX_CACHE=$SP/jaxcache_cpu IPPAS_EXPORT= taskset -c $C .venv/bin/python $SP/pw.py "$@" 2>&1 | grep --line-buffered -v Warn | grep --line-buffered -E '^  (ladder|polish|down|up|rho_crit)|^\{|Error|Traceback|error' | python3 -c "
import sys,json
n=0
for l in sys.stdin:
    if l.startswith('{'):
        r=json.loads(l); print('ROW',{k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items() if k in('seed','goal','true_goal','ok','true_ok','exact','off','gap_sum','dir_sum','nsolve','last_status','best_true_goal','time','min_gap')}); n+=1
    elif n < int('${SHOW:-1}') or not l.startswith('  '): print(l.rstrip()[:200])"
