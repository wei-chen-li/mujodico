#!/bin/bash
# release nx allocations whose worker step has ended (queue empty -> workers exit); log to release.out
end=$(( $(date +%s) + 18000 ))
while [ $(date +%s) -lt $end ]; do
  for j in $(squeue -u $USER -h -o "%i %j" | awk '$2=="nx_w"||$2=="nx_smoke"{print $1}'); do
    n=$(squeue -s -h -j $j -o "%i" | grep -v -E "\.extern$|\.batch$" | wc -l)
    if [ "$n" = 0 ]; then scancel $j; echo "$(date +%H:%M) released $j"; fi
  done
  [ -z "$(squeue -u $USER -h -o "%j" | grep -E "^nx_(w|smoke)$")" ] && break
  sleep 300
done
echo release-done
