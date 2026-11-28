#!/bin/bash
SP=/tmp/claude-1000/-home-gchou-PycharmProjects-mujodico-main-dev-mujodico/9ca7e4b3-49a1-4858-9257-9f68499176c4/scratchpad
tail -n0 -F $SP/runs/backprobe.log $SP/runs/V2/V2.jsonl $SP/runs/PB/PBW.jsonl $SP/runs/OV/OV.jsonl $SP/runs/WV/WV.jsonl $SP/runs/V2/log_fh1.txt $SP/runs/V2/log_fh2.txt $SP/runs/V2/log_k.txt $SP/runs/OV/log.txt $SP/runs/PB/logW.txt $SP/runs/V3/V2.jsonl $SP/runs/V3/PB.jsonl $SP/runs/V4/V4.jsonl $SP/runs/X/G.jsonl $SP/runs/V3/log_fh1.txt $SP/runs/V3/log_fh2.txt $SP/runs/V3/log_k1.txt $SP/runs/V3/log_k2.txt 2>/dev/null | grep --line-buffered -E '^\{|Traceback|Error:' | python3 -u -c "
import sys,json
seen=set()
for l in sys.stdin:
  try:
    r=json.loads(l)
  except Exception:
    print(l[:200].strip()); continue
  k=(r.get('task'),r.get('label'),r.get('seed'),r.get('base'))
  if k in seen: continue
  seen.add(k)
  if r.get('task')=='PushSquareKnobTable' and r.get('true_goal',1)<0.01: continue
  keys=['task','label','seed','true_goal','base','time','solves','100','50','0']
  bt=[q for q in r.get('windows',[]) if 'backtrack' in q]
  d={k:(round(r[k],4) if isinstance(r[k],float) else r[k]) for k in keys if k in r}
  if bt: d['bt']=[(q['backtrack'],round(q['goal'],4)) for q in bt]
  print(d)
"
