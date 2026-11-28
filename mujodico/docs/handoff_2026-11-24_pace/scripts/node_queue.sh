#!/bin/bash
# usage: node_queue.sh <jobid> <jobfile> <parallel>   -- job lines (see job1.sh) run on SLURM allocation <jobid>, <parallel> at a time.
# Scratch is at its file-count quota: the job list goes over stdin and EVERYTHING the runs write (rows, logs, plans,
# queue log) goes to the node-local RESDIR=/tmp/$USER/pace_results/<jobfile name>; when the queue ends it is archived to
# results/node_archives/<host>_<queue>.tgz (ONE file: scratch has a file-count quota). Node /tmp is lost after scancel.
JOB=$1; JF=$2; P=${3:-3}
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace
N=$(basename $JF .txt)
grep -v '^\s*#' $JF | grep -v '^\s*$' | srun --jobid=$JOB --overlap bash -c "export RESDIR=/tmp/\$USER/pace_results/$N; mkdir -p \$RESDIR; cat > \$RESDIR/queue.txt; xargs -P $P -I{} bash -c 'bash $D/scripts/job1.sh {}' < \$RESDIR/queue.txt > \$RESDIR/queue.log 2>&1; mkdir -p $D/results/node_archives; tar czf $D/results/node_archives/\$(hostname -s)_$N.tgz -C /tmp/\$USER/pace_results $N"
