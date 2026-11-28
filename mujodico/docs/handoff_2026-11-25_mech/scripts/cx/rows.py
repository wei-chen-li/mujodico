"""Solve counts of every arm in results/cx (rows from the logs).  usage (this folder): python3 scripts/cx/rows.py [label ...]"""
import json,glob,collections,sys,statistics as st
rows=collections.defaultdict(dict)
for f in glob.glob('results/cx/logs/log_*.txt'):
    for l in open(f,errors='ignore'):
        if l.startswith('{'):
            try: r=json.loads(l)
            except Exception: continue
            if 'true_ok' in r: rows[(r['label'],r['task'])][r['seed']]=r
for (lab,task),d in sorted(rows.items()):
    if len(sys.argv)>1 and lab not in sys.argv[1:]: continue
    for a,b in ((0,40),(40,80)):
        sub=[d[s] for s in range(a,b) if s in d]
        if not sub: continue
        ok=[r for r in sub if r['true_ok']]; ms=[r for r in sub if not r['true_ok']]
        print(f"{lab:6s} {task:18s} seeds {a}-{b-1}: {len(ok)}/{len(sub)} solved | median its solved {int(st.median([r['it']+r['ip_its'] for r in ok])) if ok else '-'} missed {int(st.median([r['it']+r['ip_its'] for r in ms])) if ms else '-'} | median time solved {int(st.median([r['time'] for r in ok])) if ok else '-'} s | misses {sorted(r['seed'] for r in ms)}")
