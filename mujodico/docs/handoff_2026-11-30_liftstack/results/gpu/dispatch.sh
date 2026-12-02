#!/bin/bash
# launch run_gate / run_alg / run_block (in that order) on whichever of the pending allocations starts first
R=$(dirname $(readlink -f $0)); JOBS="7449297 7449298 7449312 7449313"; todo="run_gate.sh run_alg.sh run_block.sh"; used=""
while [ -n "$todo" ]; do
  for j in $JOBS; do
    case " $used " in *" $j "*) continue;; esac
    st=$(squeue -h -j $j -o %T 2>/dev/null)
    if [ "$st" = RUNNING ]; then
      s=${todo%% *}; todo=$(echo $todo | cut -s -d' ' -f2-); used="$used $j"
      echo "$(date +%H:%M) $s -> job $j ($(squeue -h -j $j -o '%N %b'))"
      setsid nohup srun --jobid=$j --overlap -n1 -N1 bash $R/$s > $R/logs/${s%.sh}.step.log 2>&1 < /dev/null &
      [ -z "$todo" ] && break
    fi
  done
  sleep 60
done
for j in $JOBS; do case " $used " in *" $j "*) ;; *) scancel $j; echo "cancelled unused $j";; esac; done
echo "$(date +%H:%M) all launched"
wait
