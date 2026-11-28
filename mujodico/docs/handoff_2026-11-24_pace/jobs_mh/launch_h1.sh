#!/bin/bash
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace/scripts
R=../results/mh; A=$(cd ../results/node_archives; pwd); PY=/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/.venv/bin/python
until python3 -c "
import json,sys
s={}
for l in open('$R/rows_w1.jsonl'):
  r=json.loads(l); s.setdefault(r['label'],set()).add(r['seed'])
sys.exit(0 if all(len(s.get(k,()))>=20 for k in ('RB','RJ','RJs')) else 1)"; do sleep 120; done
for j in $(squeue -u $USER -n mh_cpu -h -o %i); do srun --jobid=$j --overlap bash -c "$PY prep_handoff.py $(cd $R; pwd)/handoff_w1 RB,RJ,RJs /tmp/\$USER/pace_results/jobs_w1_$j" 2>/dev/null | grep -c "work\|incumbent"; done
ls $R/handoff_w1 | grep -c "^R[BJs]*_"
NEW="7318894,7318895,7318896"; WC=$(squeue -u $USER -n mh_cpu2 -h -o %i | sort | tr '\n' ',' | sed 's/,$//')
python3 mh_jobs.py h1 $NEW,$WC ../jobs_mh/wave_h1.spec
for j in ${NEW//,/ }; do nohup bash node_queue.sh $j jobs_h1_$j.txt 7 > $R/logs/dispatch_h1_$j.txt 2>&1 & done
for j in ${WC//,/ }; do nohup bash -c "until ls $A/*_jobs_wc_$j.tgz >/dev/null 2>&1; do sleep 60; done; bash node_queue.sh $j jobs_h1_$j.txt 7" > $R/logs/dispatch_h1_$j.txt 2>&1 & done
echo launched h1
