#!/bin/bash
# usage: spy_when_iterating.sh <pgrep pattern> <out prefix> [seconds=180] -- wait until the process is inside the driver's
# explore() loop and not tracing/compiling, then py-spy record (raw collapsed stacks, all threads, idle included) for N s.
pat=$1; out=$2; dur=${3:-180}; SPY=$(dirname $0)/../tools/py-spy
t0=$(date +%s)
while true; do
  pid=$(pgrep -f "$pat" | head -1); [ -z "$pid" ] && { echo "no process"; exit 1; }
  st=$($SPY dump --pid $pid 2>/dev/null | sed -n '/MainThread/,/^$/p')
  if echo "$st" | grep -q "explore (" && ! echo "$st" | grep -q "batching\|_cached_lowering\|compile_or_get_cached\|trace_to_jaxpr\|lower_jaxpr"; then
    echo "iterating after $(( $(date +%s) - t0 )) s"; break; fi
  sleep 15
done
$SPY record --pid $pid -d $dur -r 50 --threads --idle -f raw -o $out.raw > $out.log 2>&1
echo done
