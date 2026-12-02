#!/bin/bash
# usage: guard.sh <min minutes> <queue file> <line...> -- run the line only if this Slurm job has >= <min> minutes left; otherwise put the
# line back on the queue and park this slot until the job ends (so an expiring job does not start work it cannot finish).
need=$1; Q=$2; shift 2; line="$*"
left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null)
mins=$(echo "$left" | awk -F'[-:]' '{ if (NF==4) print $1*1440+$2*60+$3; else if (NF==3) print $1*60+$2; else if (NF==2) print $1; else print 9999 }')
if [ -n "$mins" ] && [ "$mins" -lt "$need" ]; then
  flock "$Q.lock" bash -c "echo \"\$1\" >> \"\$0\"" "$Q" "bash $0 $need $Q $line"
  echo "$(date +%H:%M) guard: job $SLURM_JOB_ID has $mins min left, line returned" >&2; sleep 100000; exit 0
fi
bash -c "$line"
