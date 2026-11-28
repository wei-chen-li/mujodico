# PACE ICE settings for mujodico-main-dev (source this before running solver scripts).
# - home quota is small: keep jax/IP-PAS compile + export caches on /storage
# - Gurobi: campus token-server license from the gurobi/13.0.3 module (works with the venv's pip gurobipy 13.0.3);
#   do NOT `module load gurobi` in the venv (it prepends a python3.11 gurobipy to PYTHONPATH)
# node-local disk: scratch (/storage) is at its 1M FILE-COUNT quota and home is full
export IPPAS_JAX_CACHE=${IPPAS_JAX_CACHE:-/tmp/$USER/mujodico_ippas}
export GRB_LICENSE_FILE=${GRB_LICENSE_FILE:-/usr/local/pace-apps/manual/packages/gurobi/13.0.3/license/gurobi.lic}
export MUJOCO_GL=${MUJOCO_GL:-egl}
mkdir -p "$IPPAS_JAX_CACHE"
# Gurobi in the LPEC step (lpec_step._grb): cap threads (several solver processes share a node) and the MILP time limit
export GRB_THREADS=${GRB_THREADS:-2}
export GRB_TL=${GRB_TL:-60}
