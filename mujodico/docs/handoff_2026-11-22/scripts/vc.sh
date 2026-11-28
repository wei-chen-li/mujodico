#!/bin/bash
# usage: vc.sh <Task> <a:b> <label> <ncyc> [extra flags]   (F5 flags + fidelity cycles; from scratch unless --from-plans given)
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
[ -z "$DET" ] && unset XLA_FLAGS || export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"
T=$1; R=$2; L=$3; export NCYC=$4; shift 4
SAVE_DIR=$H/results/vcycle/plans .venv/bin/python $H/scripts/c1_vcycle.py $T $R $L $H/results/vcycle/vc.jsonl --qf-boost 10 --disc-mode none --start hybrid --disc-mumin 1e-2 --roll-cpu 1 --k 10 --stop-tol 0.003 --post-ok 2 --disc-frac 0.1 --kmin 2 --up 2 "$@" > $H/results/vcycle/logs/log_${L}_${T}.txt 2>&1
grep "^{" $H/results/vcycle/logs/log_${L}_${T}.txt | python3 -c "
import sys, json
n=0; ok=0
for l in sys.stdin:
    r = json.loads(l); n+=1; ok+=r['true_ok']
    print(r['label'], r['task'], r['seed'], 'OK  ' if r['true_ok'] else 'miss', 'cycles', r['cycles'], ' '.join(f\"[L{c['level']:g}{'n' if c['near'] else ''}: {c['start']:.3f}->{c['end']:.4f}]\" for c in r['cyc_log']), 'its', r['it'], 't', round(r['time'],1))
print('solved', ok, '/', n)
"
