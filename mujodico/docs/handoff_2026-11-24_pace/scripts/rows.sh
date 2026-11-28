#!/bin/bash
# usage: rows.sh <glob under /tmp/$USER/pace_results, e.g. 'e31_*/e31.jsonl'> <jobid...>  -> rows on stdout
G=$1; shift
for j in "$@"; do srun --jobid=$j --overlap bash -c "cat /tmp/\$USER/pace_results/$G 2>/dev/null" 2>/dev/null | grep '^{'; done
