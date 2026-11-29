#!/bin/bash
# peak RSS of a plain-A* run of task $1 until its first TRACE line (or 8 min / 30 GB).  usage: memprobe.sh <Task> <label>
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; cd $D; R=$D/mujodico/docs/handoff_2026-11-29_local/results/probe
mkdir -p $R
env JAX_PLATFORMS=cpu LFV=dumprs PB_CLEAN=1 RESDIR=$R bash mujodico/docs/handoff_2026-11-25_mech/scripts/run_dump.sh $1 0:1 $2 probe.jsonl \
  --ip-guard 1 --ip-cap-first 330 --ip-guard-tau 0.3 --handoff-from autobest > /dev/null 2>&1 &
sleep 5; pk=0; t0=$(date +%s)
while true; do
  p=$(pgrep -f "plfv_dum[p].py $1 0:1 $2"); [ -z "$p" ] && { echo "$1: process ended"; break; }
  r=$(ps -o rss= -p $p | tr -d ' '); [ -n "$r" ] && [ $r -gt $pk ] && pk=$r
  if grep -q TRACE $R/logs/log_$2_$1_0-1.txt 2>/dev/null; then echo "$1: first TRACE after $(( $(date +%s)-t0 )) s"; break; fi
  if [ $(( $(date +%s)-t0 )) -gt 480 ] || [ $pk -gt 31457280 ]; then echo "$1: limit hit"; break; fi
  sleep 3
done
echo "$1 peak RSS $((pk/1048576)) GB"; kill $(pgrep -f "plfv_dum[p].py $1 0:1 $2") 2>/dev/null; true
