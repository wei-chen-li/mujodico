import sys, os, pickle, time, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import block_ipm2 as BI
Bf, Sf = sys.argv[1], sys.argv[2]; tol=float(os.environ.get('TOL','1e-4')); gz=int(os.environ.get('GZ','2')); reps=int(os.environ.get('REPS','2'))
D=pickle.load(open(Bf,'rb')); S=pickle.load(open(Sf,'rb'))
kw={}
if os.environ.get('FIX0','0')=='1':
    kw.update(fixed0=(D['LB']==0).all(0)&(D['UB']==0).all(0), lb_t=D['LB'].min(0), ub_t=D['UB'].max(0))   # zero in every LP
L=BI.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],S['grp'],verbose=True,**kw)
sel=np.arange(len(D['LB']))
if os.environ.get('MULT'): sel=np.tile(sel,int(os.environ['MULT']))   # bigger batch (repeats), timing only
for rep in range(reps):
    L.last_lane_iters=None
    X,info=L.solve(D['LB'][sel],D['UB'][sel],tol=tol,n_gondzio=gz)
    ref=D['objref'][sel]; oe=np.abs(D['c']@X.T-ref)/(1+np.abs(ref))
    viol=max(max(np.max(D['Aub']@x-D['bub']),np.max(np.abs(D['Aeq']@x-D['beq'])),np.max(D['LB'][s]-x),np.max(x-D['UB'][s])) for s,x in zip(sel,X))
    print(f"rep {rep}: wall {info['wall']:.3f}s  lane-iters {L.last_lane_iters}  iters max {info['iters'].max()} sum {info['iters'].sum()}  objerr max {oe.max():.1e}  viol {viol:.1e}  err max {np.round(info['err'].max(0),6)}",flush=True)
