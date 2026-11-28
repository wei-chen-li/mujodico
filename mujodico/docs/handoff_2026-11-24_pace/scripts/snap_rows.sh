#!/bin/bash
# snapshot every node-local row of my running slices (+ archives) into results/closure/rows_snap.jsonl (one file)
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace
T=$(mktemp)
for j in $(squeue -u $USER -h -o "%i %j" | awk '$2 ~ /^(hom_|rel_|g3_|gateO)/ {print $1}'); do
  timeout 60 srun --jobid=$j --overlap bash -c 'cat /tmp/$USER/pace_results/*/*.jsonl 2>/dev/null' 2>/dev/null | grep '^{' >> $T
done
for f in $D/results/node_archives/*.tgz; do tar xzf $f -O --wildcards '*.jsonl' 2>/dev/null | grep '^{' >> $T; done
mv $T $D/results/closure/rows_snap.jsonl; echo "$(date +%T) $(wc -l < $D/results/closure/rows_snap.jsonl) rows"
