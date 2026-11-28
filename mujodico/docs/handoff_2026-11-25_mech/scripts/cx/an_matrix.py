import json, glob, collections, sys, os
import numpy as np
R='mujodico/docs/handoff_2026-11-25_mech/results'
rows=collections.defaultdict(dict)
for pat in (R+'/rg/logs/log_*.txt', R+'/se/logs/log_*.txt', R+'/se/*.jsonl', R+'/rg/*.jsonl'):
    for f in glob.glob(pat):
        dev = 'c' if f.endswith('full_c.jsonl') else ''
        for l in open(f, errors='ignore'):
            if not l.startswith('{'): continue
            try: r=json.loads(l)
            except Exception: continue
            if 'true_ok' in r and r.get('task')=='GripperCubeLift':
                rows[r['label']][r['seed']]=r
labs=sorted(rows)
print('labels', {l:len(rows[l]) for l in labs})
keep=[l for l in labs if len(rows[l])>=16]
print('      '+' '.join(f'{l[:6]:>6s}' for l in keep))
tot=collections.Counter(); n=collections.Counter()
for s in range(40):
    line=f's{s:2d}   '
    for l in keep:
        r=rows[l].get(s)
        line+=f"{'  .   ' if r is None else ('  OK  ' if r['true_ok'] else f' {r['true_goal']:.2f} ')} "
        if r is not None: n[s]+=1; tot[s]+=int(r['true_ok'])
    print(line, f'{tot[s]}/{n[s]}')
json.dump({s:(tot[s],n[s]) for s in range(40)}, open(os.path.dirname(__file__)+'/solvefrac.json','w'))
