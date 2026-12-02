#!/bin/bash
set -u
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export IPPAS_JAX_CACHE="${SLURM_TMPDIR:-/tmp}/mujodico-planar-$SLURM_JOB_ID"
tasks=(PushSphere2d PushBox2d PushT2dHard FingersSphere2dRandomizedHard)
task=${tasks[$SLURM_ARRAY_TASK_ID]}
p="$PWD/mujodico/docs/handoff_2026-12-01_pop/scripts/auto"
for seed in {0..7}; do
(
  set -e
  out="$MUJODICO_RERUN/$task/$seed"
  mkdir -p "$out"
  exec > "$out/planar-$1.log" 2>&1
  export task seed out
  if [[ $1 == plan ]]; then
    export JAX_PLATFORMS=cpu
    .venv/bin/python -u - <<'PY'
import os, sys
sys.path.insert(0, 'mujodico/docs/handoff_2026-12-01_pop/scripts/auto')
import chain
chain.RES_DIR = os.environ['out']
chain.dispatch(f"{os.environ['task']}:{os.environ['seed']}", 'rebase')
PY
  else
    controls="$out/rebase_${task}_${seed}.npz"
    [[ -f $controls ]] || exit 0
    if .venv/bin/python -c 'import json,sys; exit(not any(r.get("summary") and r.get("ok") for r in map(json.loads,open(sys.argv[1]))))' "$out/bench.jsonl"; then echo PLANNER_SOLVED; exit 0; fi
    root="$PWD/mujodico/docs"
    export SAVE_DIR="$out/polish/plans" JAX_PLATFORMS=cuda,cpu
    mkdir -p "$SAVE_DIR"
    read -r -a flags < "$root/handoff_2026-11-22/results/vcycle/V14flags.txt"
    export PYTHONPATH="$PYTHONPATH:$root/handoff_2026-11-22/scripts:$root/handoff_2026-11-14/followup/scripts"
    cls=(--mu0 1e-3 --handoff-from incumbent)
    if [[ $task == PushBox2d || $task == PushT2dHard ]]; then cls=(--mu0 1e-2 --ip-mu 0.1 --ip-mumin 0.1 --handoff-from true --restart true --lin-dev cpu); fi
    .venv/bin/python -u "$root/handoff_2026-11-22/scripts/lfddp_v.py" "$task" "$seed:$((seed+1))" rebase "$out/polish/s3pol.jsonl" --warm pip --warm-ip 80 --lm 1 --mistrust 1 --dwell 10 --par-ls 1 --ro-every 2 --cycle 2 "${cls[@]}" --lpec 0 "${flags[@]}" --from-us "$controls"
    JAX_PLATFORMS=cpu .venv/bin/python -u "$p/s3_fine.py" rebase "$task" "$seed" "$SAVE_DIR"
  fi
) || echo "$1 $task seed $seed failed" >&2
done
