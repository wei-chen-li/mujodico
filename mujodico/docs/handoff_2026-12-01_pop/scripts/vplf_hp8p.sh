#!/bin/bash
# HP8 copy of vplf_e1.sh: rows/logs -> results/hp8/polish, plans -> node /tmp (quota)
# Copy of handoff_2026-11-22/scripts/vplf.sh (E1, 2026-12-01): rows/logs/plans -> handoff_2026-12-01_pop/results/hp8/polish;
# BASE overridable (P1 = LFDDP only needs --warm none --cycle 0, and lfddp_v takes the FIRST occurrence of a flag).
# usage: vplf_e1.sh <Task> <a:b> <label> <out.jsonl-name> [extra lfddp_v.py flags]
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
E=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/results/hp8/polish
PL=/tmp/$USER/hp8_polish_plans; mkdir -p $E/logs $PL
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
source pace_env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
[ -z "$DET" ] && unset XLA_FLAGS || export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"
case "$LFV" in bench|dump) HFA=${HFA-auto};; esac
T=$1; R=$2; L=$3; O=$4; shift 4
BASE=${BASE:-"--warm pip --warm-ip 80 --lm 1 --mistrust 1 --dwell 10 --par-ls 1 --ro-every 2 --cycle 2"}
case $T in
  PushT2d*|PushBox2d) CLS="--mu0 1e-2 --ip-mu 0.1 --ip-mumin 0.1 --handoff-from ${HFA:-true} --restart true --lin-dev cpu";;
  *) CLS="--mu0 1e-3 --handoff-from ${HFA:-incumbent}";;
esac
SAVE_DIR=$PL .venv/bin/python $H/scripts/${SCRIPT:-lfddp_v.py} $T $R $L $E/$O $BASE $CLS "$@" > $E/logs/log_${L}_${T}${LOGSUF}.txt 2>&1
grep "^{" $E/logs/log_${L}_${T}${LOGSUF}.txt | python3 -c "
import sys, json
n=0; ok=0
for l in sys.stdin:
    r = json.loads(l); n+=1; ok+=r['true_ok']
    print(r['label'], r['task'], r['seed'], 'OK  ' if r['true_ok'] else 'miss', round(r['true_goal'],4), r['reason'], 'cyc', r.get('cycles'), 'its', r['it']+r['ip_its'], 't', round(r['time'],1))
print('solved', ok, '/', n)
"
