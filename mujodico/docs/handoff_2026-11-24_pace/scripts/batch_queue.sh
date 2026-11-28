#!/bin/bash
# sbatch wrapper (2026-11-25): run one job file (lines as for node_queue.sh / job1.sh) on this node, P at a time;
# outputs node-local in /tmp/$USER/pace_results/<jobfile>, archived to results/node_archives/<host>_<jobfile>.tgz at the end.
# usage: sbatch [opts] batch_queue.sh <jobfile> [P]
JF=$1; P=${2:-7}
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace
N=$(basename $JF .txt); export RESDIR=/tmp/$USER/pace_results/$N; mkdir -p $RESDIR
grep -v '^\s*#' $JF | grep -v '^\s*$' > $RESDIR/queue.txt
xargs -P $P -I{} bash -c "bash $D/scripts/job1.sh {}" < $RESDIR/queue.txt > $RESDIR/queue.log 2>&1
tar czf $D/results/node_archives/$(hostname -s)_$N.tgz -C /tmp/$USER/pace_results $N
