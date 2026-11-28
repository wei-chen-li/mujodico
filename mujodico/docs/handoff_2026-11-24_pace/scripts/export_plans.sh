#!/bin/bash
# usage: export_plans.sh <out_dir> <label-prefix> <queue-glob> <jobid...>
O=$1; L=$2; G=$3; shift 3
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev
for J in "$@"; do srun --jobid=$J --overlap bash -c "cd $D/mujodico/docs/handoff_2026-11-24_pace/scripts; $D/.venv/bin/python export_plans.py $O $L /tmp/\$USER/pace_results/$G" 2>/dev/null | grep -c npz; done
