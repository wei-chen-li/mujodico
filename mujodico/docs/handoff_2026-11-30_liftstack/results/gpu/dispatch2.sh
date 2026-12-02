#!/bin/bash
# phase A dispatcher: run_gateJ / run_BBJ / run_BBT on whichever holder job starts first; holders released when their arm ends
R=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_liftstack/results/gpu; JOBS="7450549 7450550"; todo="run_gateJ.sh run_BBT.sh"; used=""
while [ -n "$todo" ]; do
  for j in $JOBS; do
    case " $used " in *" $j "*) continue;; esac
    if [ "$(squeue -h -j $j -o %T 2>/dev/null)" = RUNNING ]; then
      s=${todo%% *}; todo=$(echo $todo | cut -s -d' ' -f2-); used="$used $j"
      echo "$(date +%H:%M) $s -> job $j ($(squeue -h -j $j -o '%N %b'))"
      ( srun --jobid=$j --overlap -n1 -N1 bash $R/$s > $R/logs/${s%.sh}.step.log 2>&1 < /dev/null; echo "$(date +%H:%M) $s finished; releasing $j"; scancel $j ) &
      [ -z "$todo" ] && break
    fi
  done
  sleep 60
done
echo "$(date +%H:%M) all phase-A arms launched"; wait; echo "$(date +%H:%M) phase A dispatcher done"
