#!/bin/bash
set -u
status=0
for ((i=SLURM_ARRAY_TASK_ID; i<68; i+=8)); do
  bash "$MUJODICO_RERUN/run.sbatch" "$1" "$i" > "$MUJODICO_RERUN/$1-$i.log" 2>&1 || status=1
done
# Polish can proceed for any seed with saved controls even if a neighboring seed fails.
echo "shard $1 $SLURM_ARRAY_TASK_ID exit summary $status"
if [[ $1 == polish ]]; then exit "$status"; fi
