#!/bin/bash
set -eu
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export IPPAS_JAX_CACHE="${SLURM_TMPDIR:-/tmp}/mujodico-rerun-$SLURM_JOB_ID"
p="$PWD/mujodico/docs/handoff_2026-12-01_pop"
i=${2:-$SLURM_ARRAY_TASK_ID}
if (( i < 16 )); then task=GripperCubeLift; seed=$((40+i)); held=$task
elif (( i < 36 )); then task=AllegroPenBoardLift20; seed=$((i-16)); held=${task}H
elif (( i < 56 )); then task=AllegroScrewdriverLift20H; seed=$((i-36)); held=$task
elif (( i < 60 )); then task=AllegroSpatulaFlipLift20; seed=$((i-56)); held=${task}H
else task=AllegroPenBoardT20H; seed=$((i-60)); held=$task
fi
out="$MUJODICO_RERUN/$task/$seed"
mkdir -p "$out"
export task seed out
echo "$1 $task seed $seed"
if [[ $1 == plan ]]; then
  export JAX_PLATFORMS=cpu LP_IPM_CACHE="$IPPAS_JAX_CACHE/lp" LP_IPM_EXE_CACHE=
  .venv/bin/python -u - <<'PY'
import os, sys
sys.path.insert(0, 'mujodico/docs/handoff_2026-12-01_pop/scripts/auto')
task, seed, out = (os.environ[k] for k in ('task', 'seed', 'out'))
if task == 'AllegroPenBoardT20H':
    import auto_e2e_multi as run
else:
    import auto_e2e as run
run.PL.RES_DIR = out
sys.argv = ['planner', f'{task}:{seed}', '--label', 'rebase', '--cand', '256', '--try', '4', '--top', '2']
run.main()
PY
else
  export TASK="$held" RESDIR="$out/polish" EXPORT_PATCHED=0 IPPAS_EXPORT= JAX_PLATFORMS=cuda,cpu TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap
  controls="$out/rebase_${task}_${seed}.npz"
  if [[ ! -f $controls ]]; then echo "NO_PLANNER_CONTROLS"; exit 0; fi
  if .venv/bin/python -c 'import json,sys; exit(not any(r.get("summary") and r.get("ok") for r in map(json.loads,open(sys.argv[1]))))' "$out/bench.jsonl"; then
    echo "PLANNER_SOLVED"
    exit 0
  fi
  if [[ $task == GripperCubeLift ]]; then
    wrapper=fpjmr.sh
    export XFLAGS="--from-us $controls" MEMFRAC=0.2
  else
    wrapper="$p/scripts/geo/tool_fast_geo.sh"
    export FROM_US="$controls" MEMFRAC=0.3 ITER_CAP=2000 FEFF=1
  fi
  bash mujodico/docs/handoff_2026-11-30_speed/scripts/fast.sh quick "$seed" rebase "$wrapper"
  plan="$RESDIR/plans/rebase_${held}_${seed}.npz"
  if [[ -f $plan ]]; then
    JAX_PLATFORMS=cpu .venv/bin/python -u "$p/scripts/auto/check_fine.py" "$task" "$plan"
  fi
fi
