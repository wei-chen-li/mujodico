#!/bin/bash
# Recommended one-shot recipes of 2026-11-22 (HANDOFF_trust_ratio.md section 10), by task class.
# usage: run_recipe.sh <Task> <a:b> <out.jsonl> [fast|safe] [extra c1_accept.py flags...]
#   fast (default): recipe F5 = R + CPU rollouts + k 10 + stop 0.003 + <= 2 bursts after 0.01 + discovery needs a 10% gain
#   safe:           recipe F4 = R + CPU rollouts + stop 0.003 + <= 2 bursts after 0.01 (R's k 20)
# Pushing tasks with long open-loop horizons add the TVLQR projection (PushBox2d) or use the wide-smoothing
# discovery (PushSquareKnobTable); see the case list below.
H=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22
T=$1; RNG=$2; OUT=$3; MODE=${4:-fast}; if [ $# -ge 4 ]; then shift 4; else shift $#; fi
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_FLAGS   # deterministic XLA ops make the solver ~2x slower
B="--qf-boost 10 --disc-mode none --start hybrid --disc-mumin 1e-2 --roll-cpu 1 --stop-tol 0.003 --post-ok 2"
case $MODE in
  fast) S="--k 10 --kmin 2 --disc-frac 0.1" ;;
  safe) S="" ;;
  *) echo "mode must be fast or safe"; exit 1 ;;
esac
case $T in
  PushSquareKnobTable)
    D='[{"smoothing":100,"iters":75,"mu_init":0.1,"mu_min":0.1},{"smoothing":10,"iters":75,"mu_init":0.1,"mu_min":0.1}]'
    FL=(--mu0 0.1 --project lqr --start true --k 50 --budget 200 --disc-mode last --disc "$D" --roll-cpu 1 --stop-tol 0.003 --post-ok 2) ;;
  PushBox2d)
    FL=(--mu0 0.1 $B $S --project lqr) ;;
  *)
    FL=(--mu0 1e-3 $B $S) ;;
esac
exec .venv/bin/python $H/scripts/c1_accept.py "$T" "$RNG" "recipe_$MODE" "$OUT" "${FL[@]}" "$@"
