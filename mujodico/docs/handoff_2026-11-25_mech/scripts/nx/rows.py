"""Solve counts per arm (rows from the logs).  usage (this folder): python3 scripts/nx/rows.py [results/<dir>] [label ...]  (default results/nx)"""
import json,glob,collections,sys,statistics as st
rows=collections.defaultdict(dict)
for f in glob.glob((sys.argv[1] if len(sys.argv)>1 and sys.argv[1].startswith('results/') else 'results/nx')+'/logs/log_*.txt'):
    for l in open(f,errors='ignore'):
        if l.startswith('{'):
            try: r=json.loads(l)
            except Exception: continue
            if 'true_ok' in r: rows[(r['label'],r['task'])][r['seed']]=r
for (lab,task),d in sorted(rows.items()):
    _a=[a for a in sys.argv[1:] if not a.startswith('results/')]
    if _a and lab not in _a: continue
    for a,b in ((0,20),(20,40),(40,80)) if task.startswith("GripperCubeStack") else ((0,40),(40,80)):
        sub=[d[s] for s in range(a,b) if s in d]
        if not sub: continue
        ok=[r for r in sub if r['true_ok']]; ms=[r for r in sub if not r['true_ok']]
        print(f"{lab:6s} {task:18s} seeds {a}-{b-1}: {len(ok)}/{len(sub)} solved | median its solved {int(st.median([r['it']+r['ip_its'] for r in ok])) if ok else '-'} missed {int(st.median([r['it']+r['ip_its'] for r in ms])) if ms else '-'} | median time solved {int(st.median([r['time'] for r in ok])) if ok else '-'} s | misses {sorted(r['seed'] for r in ms)}")
