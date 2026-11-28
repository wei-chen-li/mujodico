"""One line per census arm: feasibility-aware straddle counts by approach sector.  usage: sumarms.py label:dir[,dir]:a:b[:Task] ..."""
import sys, os, json
sys.argv_backup=sys.argv; sys.argv=[sys.argv[0]]
S_=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S_)
import numpy as np
import importlib.util
spec=importlib.util.spec_from_file_location('blow', S_+'/an_feas.py'); blow=importlib.util.module_from_spec(spec); spec.loader.exec_module(blow)
import pickle
def resto(p):
    recs=[r for r in pickle.load(open(p,'rb')) if r['kind']=='ip']
    first=[]
    for q in recs:
        if first and int(q['it'])<int(first[-1]['it']): break
        first.append(q)
    k=None
    for q in first:
        tr=np.asarray(q['tr']); i1=np.where(tr[:,1]==1)[0]
        if len(i1): k=int(q['it'])-int(tr[-1,0])+int(tr[i1[0],0]); break
    return k, int(first[-1]['status']), int(first[-1]['it'])
SECT=((180,213.7,'A'),(213.7,241,'B'),(241,270.1,'C'))
print(f"{'arm':7s} {'n':>3s} | {'feasible straddle: ever':>23s} {'at last feasible':>16s} | by sector ever/n  A        B        C     | last-feasible classes: STRAD adj same coll far | restoration entered (before 100) | median it of first straddle | plan lift p<0.3 | true r<0.3")
for sp in sys.argv_backup[1:]:
    parts=sp.split(':'); lab=parts[0]; dirs=parts[1].split(','); a,b=int(parts[2]),int(parts[3]); task=parts[4] if len(parts)>4 else 'GripperCubeLift'
    rows=[]; res=[]
    for seed in range(a,b):
        for d in dirs:
            p=f'{blow.R}/{d}/{lab}_{seed}.pkl'
            if os.path.exists(p):
                try:
                    r=blow.analyse(lab,d,seed,task); rr=resto(p)
                except Exception as e:
                    print('ERR',lab,seed,e); continue
                rows.append(r); res.append(rr); break
    n=len(rows)
    if not n: print(lab,'no data'); continue
    cl=[(r['last_feas'] or (0,'none'))[1] for r in rows]
    ever=[r['ever_feas'] for r in rows]
    sec=''
    for lo,hi,nm in SECT:
        sub=[r for r in rows if lo<=r['phi']<hi]
        sec+=f" {sum(r['ever_feas'] is not None for r in sub):2d}/{len(sub):2d}   "
    ne=[e for e in ever if e is not None]
    print(f"{lab:7s} {n:3d} | {len(ne):23d} {sum(c=='STRAD' for c in cl):16d} |                 {sec}|            {sum(c=='STRAD' for c in cl):11d} {sum(c=='adj' for c in cl):3d} {sum(c=='same' for c in cl):4d} {sum(c=='coll' for c in cl):4d} {sum(c in ('far','none') for c in cl):3d} | {sum(x[0] is not None for x in res):10d} ({sum(x[0] is not None and x[0]<100 for x in res)})                  | {int(np.median(ne)) if ne else -1:10d}                  | {sum(r['pmin']<0.3 for r in rows):6d}          | {sum(r['rmin']<0.3 for r in rows):4d}")
    json.dump(rows, open(f'{S_}/sum_{lab}.json','w'), default=str)
