#!/bin/bash
# release holder 7452005 once F50SF has 20 rows (F50C stopped early: 0/22 vs LFJ 2/22 on the same seeds) (or the holder is gone)
R=$(dirname $(readlink -f $0))
while true; do
  n=$(python3 -c "
import json
d={}
for l in open('$R/fric/full.jsonl'):
  if l.startswith('{'): r=json.loads(l); d.setdefault(r['label'],set()).add(r['seed'])
print(int(len(d.get('F50SF',()))>=20 and True))")
  [ "$n" = 1 ] && { echo "$(date +%H:%M) F50SF complete (F50C stopped at partial); releasing 7452005" >> $R/logs/dispatch2.log; scancel 7452005; break; }
  [ -z "$(squeue -h -j 7452005 -o %T)" ] && break
  sleep 120
done
