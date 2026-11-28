"""Full-solver arms: solved x (feasible straddle anywhere in the first exploration), and what the first exploration's best plan / true metric were.
usage (repo root): an_full.py label[:a:b] ..."""
import sys, os, json, glob, importlib.util, collections
S_=os.path.dirname(os.path.abspath(__file__)); av=sys.argv; sys.argv=[av[0]]
spec=importlib.util.spec_from_file_location('blow', S_+'/an_feas.py'); blow=importlib.util.module_from_spec(spec); spec.loader.exec_module(blow)
R=blow.R
for sp in av[1:]:
    parts=sp.split(':'); lab=parts[0]; a,b=(int(parts[1]),int(parts[2])) if len(parts)>2 else (0,40)
    rows={}
    for f in glob.glob(f'{R}/cx/logs/log_{lab}_*.txt'):
        for l in open(f,errors='ignore'):
            if l.startswith('{'):
                try: r=json.loads(l)
                except Exception: continue
                if r.get('label')==lab and 'true_ok' in r: rows[r['seed']]=r
    tab=collections.Counter(); det=[]
    for s in range(a,b):
        if s not in rows: continue
        an=blow.analyse(lab,'cx',s,cut_restart=False)
        if an is None: continue
        ok=bool(rows[s]['true_ok']); st=an['ever_feas'] is not None
        tab[(st,ok)]+=1
        if not ok: det.append((s,'ABC'[int(an['phi']>=213.7)+int(an['phi']>=241)],'straddle' if st else (an['last_feas'] or (0,'none'))[1], round(an['pmin'],2), round(an['rmin'],2)))
    n=sum(tab.values()); sol=tab[(True,True)]+tab[(False,True)]
    its=sorted(rows[s]['it']+rows[s]['ip_its'] for s in rows if a<=s<b and rows[s]['true_ok']); mis=sorted(rows[s]['it']+rows[s]['ip_its'] for s in rows if a<=s<b and not rows[s]['true_ok'])
    print(f"{lab} seeds {a}-{b-1}: solved {sol}/{n} | straddle in first exploration: {tab[(True,True)]+tab[(True,False)]} (solved {tab[(True,True)]}) ; none: {tab[(False,True)]+tab[(False,False)]} (solved {tab[(False,True)]}) | median its solved {its[len(its)//2] if its else '-'} missed {mis[len(mis)//2] if mis else '-'}")
    print('   misses (seed, sector, first-exploration class, best plan metric, best true metric):', det)
