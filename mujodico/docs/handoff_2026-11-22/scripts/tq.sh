#!/bin/bash
# Sequential queue for the trust-ratio session: one job on the GPU at a time.
# usage: tq.sh <specfile>   each line: <det 0|1> <script t|r> <Task> <a:b> <label> <out-basename> [flags...]
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
O=${O:-$H/results/trust_ratio}
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
while read -r det sc task rng label outb flags; do
  [[ -z "$det" || "$det" == \#* ]] && continue
  if [[ "$det" == 1 ]]; then export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"; else unset XLA_FLAGS; fi
  case $sc in t) S=$H/scripts/trust_ratio_rs.py ;; h) S=$H/scripts/homotopy.py ;; p) S=$H/scripts/pip.py ;; l) S=$H/scripts/lfddp.py ;; *) S=$H/scripts/c1_accept.py ;; esac
  echo "$(date +%T) START $sc $task $rng $label $flags"
  .venv/bin/python $S $task $rng $label $O/$outb.jsonl $flags > $O/logs/${label}_${task}.txt 2>&1
  rc=$?
  echo "$(date +%T) END $label $task rc=$rc $(.venv/bin/python -c "
import json,sys,numpy as np
rs=[json.loads(l) for l in open('$O/$outb.jsonl') if l.strip()]
rs=[r for r in rs if r['label']=='$label' and r['task']=='$task']
print(f\"ok {sum(r['true_ok'] for r in rs)}/{len(rs)} its_med {np.median([r['it'] for r in rs]):.0f} t_med {np.median([r['time'] for r in rs]):.2f} t_tot {sum(r['time'] for r in rs):.0f}\")" 2>&1 | tail -1)"
done < "$1"
echo "$(date +%T) QUEUE DONE $1"
