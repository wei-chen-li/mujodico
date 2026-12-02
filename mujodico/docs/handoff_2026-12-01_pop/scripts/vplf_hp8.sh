#!/bin/bash
# HP8 copy (2026-12-01) of handoff_2026-11-25_mech/scripts/vplfA.sh: rows/logs -> results/hp8/gate (HP8_OUT), plans -> node /tmp; SCRIPT = absolute path
# usage: vplfA.sh (copy of handoff_2026-11-22/scripts/vplf.sh with command-line override)  vplf.sh <Task> <a:b> <label> <out.jsonl-name> [extra lfddp_v.py flags]
# PLF settings of HANDOFF_trust_ratio.md §14.5 by task class + extra flags; rows -> results/vcycle/<out>, plans -> results/vcycle/plans
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
E=${HP8_OUT:-/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/results/hp8/gate}; mkdir -p $E/logs; PL=${HP8_PLANS:-/tmp/$USER/hp8_plans}; mkdir -p $PL
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
[ -z "$DET" ] && unset XLA_FLAGS || export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"
# CPU1T=1: single-threaded Eigen on the CPU devices (read-outs, line search, backward pass); roundoff-level changes on Allegro
[ -n "$CPU1T" ] && export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_cpu_multi_thread_eigen=false"
# 2026-11-26: A* is the default on the drivers that have it (LFV=bench|dump): class hand-off -> auto (HFA= to override)
case "$LFV" in bench|dump) HFA=${HFA-auto};; esac
T=$1; R=$2; L=$3; O=$4; shift 4
BASE="--warm pip --warm-ip 80 --lm 1 --mistrust 1 --dwell 10 --par-ls 1 --ro-every 2 --cycle 2"
case $T in
  PushT2d*|PushBox2d) CLS="--mu0 1e-2 --ip-mu 0.1 --ip-mumin 0.1 --handoff-from ${HFA:-true} --restart true --lin-dev cpu";;
  *Knob*) CLS="--sig0 10 --mu0 1e-2 --ip-mu 0.1 --ip-mumin 0.1 --lin-dev cpu --handoff-from ${HFA:-incumbent}";;
  PushSphere*|PushMulti*) CLS="--mu0 1e-2 --lin-dev cpu --handoff-from ${HFA:-incumbent}";;
  *) CLS="--mu0 1e-3 --handoff-from ${HFA:-incumbent}";;
esac
# 2026-11-26 (vplfA): flags given on the command line override the class / base ones (lfddp_v's opt() takes the FIRST
# occurrence): drop "--flag value" pairs from BASE / CLS when the extra flags contain --flag
FIXED=($BASE $CLS); KEEP=()
i=0; while [ $i -lt ${#FIXED[@]} ]; do f=${FIXED[$i]}
  if [[ "$f" == --* ]] && [[ " $* " == *" $f "* ]]; then
    if [ $((i+1)) -lt ${#FIXED[@]} ] && [[ "${FIXED[$((i+1))]}" != --* ]]; then i=$((i+2)); else i=$((i+1)); fi; continue
  fi
  KEEP+=("$f"); i=$((i+1)); done
SAVE_DIR=$PL .venv/bin/python ${SCRIPT:-$H/scripts/lfddp_v.py} $T $R $L $E/$O "${KEEP[@]}" "$@" > $E/logs/log_${L}_${T}${LOGSUF}.txt 2>&1
grep "^{" $E/logs/log_${L}_${T}${LOGSUF}.txt | python3 -c "
import sys, json
n=0; ok=0
for l in sys.stdin:
    r = json.loads(l); n+=1; ok+=r['true_ok']
    print(r['label'], r['task'], r['seed'], 'OK  ' if r['true_ok'] else 'miss', round(r['true_goal'],4), r['reason'], 'cyc', r.get('cycles'), ' '.join(f\"[s{c['sig']:g} {c['its']}{c['hand'][0]}: {c['start']:.3f}->{c['after_ip']:.3f}]\" for c in r.get('cyc_log',[])), 'its', r['it']+r['ip_its'], 't', round(r['time'],1))
print('solved', ok, '/', n)
"
