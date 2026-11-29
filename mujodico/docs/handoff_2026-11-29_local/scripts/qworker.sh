#!/bin/bash
# usage: qworker.sh <queue file> <pattern> -- pops the first non-empty line (flock) and runs it (bash -c, background) whenever
# fewer than $(cat <queue>.slots) processes match `pgrep -f <pattern>` (default 2); polls every 30 s.  Edit <q>.slots live.
# Started -> <q>.started, finished -> <q>.done.  Exits after IDLE_MAX s with an empty queue and nothing running.
Q=$1; PAT=$2; IDLE_MAX=${IDLE_MAX:-36000}
touch "$Q"; [ -e "$Q.slots" ] || echo 2 > "$Q.slots"
idle=0
while true; do
  n=$(pgrep -fc -- "$PAT"); P=$(cat "$Q.slots")
  if [ "$n" -lt "$P" ]; then
    line=$(flock "$Q.lock" bash -c 'l=$(grep -m1 -v "^\s*$" "$0"); if [ -n "$l" ]; then grep -v -x -F -- "$l" "$0" > "$0.tmp"; mv "$0.tmp" "$0"; fi; echo "$l"' "$Q")
    if [ -n "$line" ]; then
      idle=0; echo "$(date +%H:%M) $line" >> "$Q.started"
      ( systemd-run --user --scope -q -p MemoryMax=$(cat "$Q.memmax" 2>/dev/null || echo 11G) -p MemorySwapMax=0 bash -c "$line"; echo "$(date +%H:%M) rc=$? $line" >> "$Q.done" ) &
      sleep 20; continue
    fi
  fi
  if [ "$n" -eq 0 ] && [ -z "$(grep -m1 -v '^\s*$' "$Q")" ]; then idle=$((idle+30)); [ $idle -gt $IDLE_MAX ] && break; fi
  sleep 30
done
