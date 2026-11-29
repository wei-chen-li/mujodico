#!/bin/bash
# 2026-11-28 r3: Slurm schedules jobs but new steps never execute (since ~16:00).  Every 10 min submit a trivial probe; when a
# probe actually writes output, submit the r3 pull workers (4 CPU, 2 GPU) and exit.  Log: results/probe/watch.log
R=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-28_r3
P=$R/results/probe; mkdir -p $P
log() { echo "$(date +%H:%M) $*" >> $P/watch.log; }
log "watcher start (pid $$)"
for round in $(seq 1 80); do
  j=$(sbatch --parsable -A gtisc -p ice-cpu -N1 -c 1 --mem=1G -t 0:05:00 -J r3_probe -o $P/probe_%j.out --wrap 'echo OK $(hostname) $(date +%H:%M)')
  log "probe $j submitted"
  ok=0
  for k in $(seq 1 30); do   # up to 15 min
    sleep 30
    if grep -q '^OK' $P/probe_$j.out 2>/dev/null; then ok=1; break; fi
  done
  if [ $ok = 1 ]; then
    log "probe $j EXECUTED: $(cat $P/probe_$j.out) -> submitting workers"
    for i in 1 2 3 4; do log "cpu worker $(sbatch --parsable $R/scripts/cpu_worker.sbatch)"; done
    for i in 1 2; do log "gpu worker $(sbatch --parsable $R/scripts/gpu_worker.sbatch)"; done
    exit 0
  fi
  log "probe $j state $(squeue -h -j $j -o %T 2>/dev/null) without output -> cancel"
  scancel $j 2>/dev/null
  sleep 600
done
log "watcher gave up"
