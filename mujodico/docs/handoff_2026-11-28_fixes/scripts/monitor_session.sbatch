#!/bin/bash
#SBATCH -A gtisc -p ice-cpu -c 2 --mem=8G -t 5:30:00 -J fx_mon
#SBATCH -o /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-28_fixes/results/monitor/mon_%j.out
# User request 2026-11-28 01:30: from 04:35, a separate Claude session monitors session eac93abf (fixes session); if that
# session has stopped (transcript unwritten for >= 90 min) it is resumed headlessly.  Re-checks every 20 min until 09:30.
B=/home/hice1/gchou3/.vscode-server/extensions/anthropic.claude-code-2.1.332-linux-x64/resources/native-binary/claude
SID=eac93abf-c8a2-49ff-a14a-2eb0771cbdf7
TR=/home/hice1/gchou3/.claude/projects/-storage-ice1-5-3-gchou3-mujodico-dev-mujodico-transfer-2026-11-24/$SID.jsonl
FX=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-28_fixes
M=$FX/results/monitor
for v in $(env | grep -o "^SLURM_[A-Z_]*" | grep -v "^SLURM_CONF$"); do unset $v; done   # so srun/salloc inside act as from a login shell
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24    # the session's project directory (needed by --resume)
age() { echo $(( ( $(date +%s) - $(stat -c %Y $TR) ) / 60 )); }
echo "$(date) monitor start; transcript age $(age) min"
# 1. the monitoring session (one-shot health check of the session and its jobs)
$B -p --permission-mode auto "You are a MONITOR session launched at $(date +%H:%M) by a Slurm job at the user's request. Another Claude session ($SID, the overnight 'fixes session'; notes in $FX/NOTES.md) is running experiments on PACE ICE. Do NOT run experiments or edit code. Tasks: (1) report the age in minutes of its transcript $TR (stopped if >= 90 min); (2) check squeue -u \$USER for jobs named fx_* (CPU slices fx_c, dispatchers fx_disp / fx_gdisp, GPU fx_g / fx_gw); for each queue ($FX/results/cpu/queue.txt, $FX/results/gpu/queue.txt) say how many lines remain and whether workers are running; (3) if a queue still has lines but its allocations or dispatcher died, request replacement allocations (CPU: salloc --no-shell -A gtisc -p ice-cpu -N1 -c 18 --mem=90G -t 6:00:00 -J fx_c; GPU: sbatch $FX/scripts/gpu_worker.sbatch) and restart the CPU dispatcher (sbatch -A gtisc -p ice-cpu -c 1 --mem=2G -t 8:00:00 -J fx_disp -o $FX/results/cpu/disp_%j.out /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts/dispatch_pull.sh $FX/results/cpu/queue.txt <jobid>:4 ...); (4) list solver logs under $FX/results/*/logs with a Traceback. Write a short report to $M/report_$(date +%H%M).txt and finish." > $M/monitor_session_$(date +%H%M).log 2>&1
echo "$(date) monitor session done"
# 2. restart loop
n=0
while [ $(date +%H%M | sed 's/^0*//') -lt 930 ] && [ $n -lt 3 ]; do
  a=$(age)
  if [ $a -ge 90 ]; then
    n=$((n+1)); echo "$(date) transcript age $a min -> resuming session $SID (restart $n)"
    $B -p --resume $SID --permission-mode auto "You were restarted by the monitor job at $(date +%H:%M) because this session stopped (no activity for $a min). Continue the fixes session: read $FX/NOTES.md and the monitor report in $M, check the queues and results, and keep working on the plan (fixes 1-4 + fallbacks for cube stack and Allegro, then new general fixes), documenting in NOTES.md. Keep every wait <= 45 min so the monitor sees activity." >> $M/resume_$n.log 2>&1
    echo "$(date) resumed session returned (exit $?)"
  else
    echo "$(date) alive (transcript age $a min)"; sleep 1200
  fi
done
echo "$(date) monitor end"
