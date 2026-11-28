#!/bin/bash
# collect every wave's node-local rows into results/mh/rows_<wave>.jsonl; print a per-label count line
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace/scripts; R=../results/mh
ALL=$(squeue -u $USER -h -o "%i %j" | awk '$2 ~ /^mh_/ {print $1}')
for w in w1 wc w2 h1 fa1 w4 h2 w5 h3 w6 w7 w8 w9 w10 w11; do
  ls jobs_${w}_*.txt >/dev/null 2>&1 || continue
  bash mh_collect.sh "jobs_${w}_*/[wh]*.jsonl" $R/rows_$w.jsonl $ALL
  for a in ../results/node_archives/*_jobs_${w}_*.tgz; do [ -f "$a" ] && tar xzOf $a --wildcards '*/[wh]*.jsonl' 2>/dev/null | grep '^{'; done >> $R/rows_$w.jsonl
done
cat $R/rows_*.jsonl | python3 -c "
import sys,json,collections
c=collections.Counter(); ok=collections.Counter(); seen=set()
for l in sys.stdin:
  try: r=json.loads(l)
  except Exception: continue
  k=(r['label'],r['seed'],r['task'])
  if k in seen: continue
  seen.add(k); c[r['label']]+=1; ok[r['label']]+=r['true_ok']
print(' '.join(f'{k}:{ok[k]}/{c[k]}' for k in sorted(c)))"
