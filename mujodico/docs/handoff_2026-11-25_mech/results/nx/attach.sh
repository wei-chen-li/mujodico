#!/bin/bash
# attach a pull dispatcher to every RUNNING nx_w allocation not yet dispatched; stop when none pending (or after 4 h)
D=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech
Q=$D/results/nx/queue.txt; end=$(( $(date +%s) + 14400 ))
while [ $(date +%s) -lt $end ]; do
  squeue -u $USER -n nx_w -h -t R -o "%i %C" | while read j c; do
    grep -qx $j $D/results/nx/dispatched.txt && continue
    [ -s $Q ] || continue
    P=$(( c / 3 )); echo $j >> $D/results/nx/dispatched.txt
    sbatch -A gtisc -p ice-cpu -c 1 --mem=2G -t 18:00:00 -J nx_disp -o $D/results/nx/disp_$j.out $D/scripts/dispatch_pull.sh $Q $j:$P
    echo "$(date +%H:%M) attached $j P=$P"
  done
  [ -z "$(squeue -u $USER -n nx_w -h -t PD)" ] && break
  [ -s $Q ] || break
  sleep 120
done
echo attach-done
