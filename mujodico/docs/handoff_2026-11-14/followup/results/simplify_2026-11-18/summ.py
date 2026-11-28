import json,sys,time,os,numpy as np
f=sys.argv[1]; exp=dict(a.split('=') for a in sys.argv[2:])  # key "task|label"=count
seen=set(); n=0
while True:
    rows=[json.loads(l) for l in open(f)] if os.path.exists(f) else []
    if len(rows)!=n:
        n=len(rows); g={}
        for r in rows: g.setdefault(r['task']+'|'+r['label'],[]).append(r)
        for k,rs in g.items():
            if k in seen or len(rs)<int(exp.get(k,10**9)): continue
            seen.add(k); tg=np.array([r['true_goal'] for r in rs])
            print(k, f"true_ok {int((tg<0.01).sum())}/{len(rs)}  plan_ok {sum(r['ok'] for r in rs)}  consistent(resid<0.05) {sum(r['resid']<0.05 for r in rs)}  lqr_ok {sum(r['lqr_ok'] for r in rs)}  median_true {np.median(tg):.3g}  median_t {np.median([r['time'] for r in rs]):.0f}s", flush=True)
    if os.path.exists(os.path.dirname(f)+'/done_'+os.path.basename(f)) and len(seen)==len(exp): break
    for l in open(os.path.dirname(f)+'/fail.txt') if os.path.exists(os.path.dirname(f)+'/fail.txt') else []:
        if l not in seen: seen.add(l); print('FAIL', l.strip(), flush=True)
    time.sleep(20)
