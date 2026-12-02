#!/bin/bash
#SBATCH -A gtisc -p coe-gpu --gres=gpu:h200:1 -c 8 --mem=64G -t 1:00:00 -J lp_prior
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-12-01_pop/logs/auto/lp_prior_%j.log
# Precompute plan.py's LP priors on a GPU (one process, batched). Usage:
#   sbatch mujodico/docs/handoff_2026-12-01_pop/scripts/auto/lp_prior_worker.sh GripperCubeLift:40-79 AllegroBBarLift20H:0-19
#   or inside an allocation:  srun --jobid=J --overlap -n1 -N1 bash .../lp_prior_worker.sh GripperCubeLift:40-79
# then launch plan.py arms as usual (cube8.sh etc.): they load the cached priors instead of running HiGHS.
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
source pace_env.sh >/dev/null 2>&1
unset JAX_PLATFORMS
export PYTHONUNBUFFERED=1
exec .venv/bin/python mujodico/docs/handoff_2026-12-01_pop/scripts/auto/lp_prior_worker.py "$@"
