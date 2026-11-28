#!/bin/bash
# usage: mh_collect.sh <queue-glob e.g. 'jobs_w1_*/w1.jsonl'> <out.jsonl> <jobid...>  -- node-local rows -> one storage file (overwrite)
G=$1; O=$2; shift 2
for j in "$@"; do srun --jobid=$j --overlap bash -c "cat /tmp/\$USER/pace_results/$G 2>/dev/null" 2>/dev/null | grep '^{'; done > $O.tmp; mv $O.tmp $O
