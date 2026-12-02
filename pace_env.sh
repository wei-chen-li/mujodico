# PACE ICE settings for mujodico-main-dev (source this before running solver scripts).
# - home quota is small: keep jax/IP-PAS compile + export caches on /storage
# - Gurobi: campus token-server license from the gurobi/13.0.3 module (works with the venv's pip gurobipy 13.0.3);
#   do NOT `module load gurobi` in the venv (it prepends a python3.11 gurobipy to PYTHONPATH)
# node-local disk: scratch (/storage) is at its 1M FILE-COUNT quota and home is full
# 2026-11-29: PACE keeps the cache node-local (scratch file quota); elsewhere ~/.cache (survives reboots; /tmp is wiped)
if [ -d /storage/ice1 ]; then export IPPAS_JAX_CACHE=${IPPAS_JAX_CACHE:-/tmp/$USER/mujodico_ippas}   # 2026-11-29 22:15: node-local again -- the shared scratch cache (24k files) hit the 1M FILE quota
else export IPPAS_JAX_CACHE=${IPPAS_JAX_CACHE:-$HOME/.cache/mujodico_ippas}; fi
# Gurobi (the V15 flags run --lpec): PACE token-server license if present, else ~/gurobi.lic (2026-11-29 workstation)
_PACE_GRB=/usr/local/pace-apps/manual/packages/gurobi/13.0.3/license/gurobi.lic
if [ -e $_PACE_GRB ]; then export GRB_LICENSE_FILE=${GRB_LICENSE_FILE:-$_PACE_GRB}; else export GRB_LICENSE_FILE=${GRB_LICENSE_FILE:-$HOME/gurobi.lic}; fi
export MUJOCO_GL=${MUJOCO_GL:-egl}
mkdir -p "$IPPAS_JAX_CACHE"
# Gurobi in the LPEC step (lpec_step._grb): cap threads (several solver processes share a node) and the MILP time limit
export GRB_THREADS=${GRB_THREADS:-2}
export GRB_TL=${GRB_TL:-60}
# 2026-11-29 pm (user OK): skip LPEC rounds on full cube-stack / capsule-stack runs while the best true goal is > 0.2 (0 LPEC
# solves there in 321 historical runs starting > 0.1).  Sourced by run_dump.sh, so $1 is the task.  LPEC_MAXR=inf disables.
case "$1" in GripperCubeStack*|GripperCapsuleStack*) [[ "$1" == *Grasped* ]] || export LPEC_MAXR=${LPEC_MAXR:-0.2};; esac
