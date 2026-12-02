import sys, os, pickle, time, numpy as np, json
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import pdlp_batch as PB
D=pickle.load(open(sys.argv[1],'rb')); variants=json.loads(sys.argv[2]); maxit=int(sys.argv[3]) if len(sys.argv)>3 else 30000
sel=np.nonzero(D['tref']>0.1)[0] if os.environ.get('HARD','1')=='1' else np.arange(len(D['LB']))
print('LPs',list(sel),'ref obj',np.round(D['objref'][sel],4))
cache={}
for v in variants:
    bk=(v.get('dtype','float32'),v.get('ruiz',10),v.get('pc',True))
    if bk not in cache: cache[bk]=PB.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],dtype=bk[0],ruiz=bk[1],pc=bk[2])
    L=cache[bk]; kw={k:x for k,x in v.items() if k not in ('dtype','ruiz','pc','warm')}
    X0=None
    if v.get('warm')=='last':   # warm start every LP from the reference solution of the all-available LP (one shared solve)
        X0=np.repeat(D['Xref'][[4]],len(sel),0).T
    X,info=L.solve(D['LB'][sel],D['UB'][sel],max_iter=maxit,tol=kw.pop('tol',1e-4),X0=X0,**kw)
    oe=np.abs(info['obj']-D['objref'][sel])/(1+np.abs(D['objref'][sel]))
    print(json.dumps(v),f"wall {info['wall']:.1f}s iters {info['iters']} done {info['done'].sum()}/{len(sel)} done_it {list(info['done_it'])} max objerr {oe.max():.1e} kkt max {info['kkt'].max():.1e}",flush=True)
