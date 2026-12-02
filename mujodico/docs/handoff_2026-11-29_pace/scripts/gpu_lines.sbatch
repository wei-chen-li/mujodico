#!/bin/bash
# runs every line of $1 concurrently on one GPU (one process per arm, all seeds inside).  Several jobs may be submitted for the same
# lines file on different GPU types / QoS: the first to start claims it (atomic mkdir) and the others exit at once.
#SBATCH -A gtisc --gres=gpu:1 -c 16 --mem=128G -t 6:00:00 -J p29_f
L=$1
mkdir "$L.claim" 2>/dev/null || { echo "lines $L already claimed"; exit 0; }
echo "$SLURM_JOB_ID $(hostname -s) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" > "$L.claim/by"
for j in $(cat "$L.siblings" 2>/dev/null); do [ "$j" != "$SLURM_JOB_ID" ] && scancel "$j" 2>/dev/null; done
while IFS= read -r line; do [ -z "$line" ] && continue; echo "$(date +%H:%M) $(hostname -s) $SLURM_JOB_ID start: $line" >> $L.log; ( bash -c "$line"; echo "$(date +%H:%M) $SLURM_JOB_ID rc=$? end: $line" >> $L.log ) & sleep 30; done < $L
wait
