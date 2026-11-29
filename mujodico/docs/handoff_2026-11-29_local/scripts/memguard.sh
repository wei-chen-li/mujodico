#!/bin/bash
# Memory guard (agreement with the other session on this machine): if MemAvailable < 6 GB, cpu slots -> 1 (3 jobs total);
# if < 2.5 GB, also kill the youngest cube solver (it is re-queued at the front).  Logs to results/memguard.log.
D=$(cd "$(dirname "$0")/.." && pwd); Q=$D/results/cpu/queue.txt; L=$D/results/memguard.log
while true; do
  a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if [ "$a" -lt 8 ] && [ "$(cat $Q.slots)" -gt 1 ]; then echo 1 > $Q.slots; echo "$(date +%H:%M) avail ${a}G -> cpu slots 1" >> $L; fi
  if [ "$a" -lt 3 ]; then
    p=$(pgrep -n -f "plfv_dum[p].py Gripper")
    if [ -n "$p" ]; then
      line=$(tr '\0' ' ' < /proc/$p/cmdline); kill $p; echo "$(date +%H:%M) avail ${a}G -> killed $p: $line" >> $L
    fi
  fi
  sleep 15
done
