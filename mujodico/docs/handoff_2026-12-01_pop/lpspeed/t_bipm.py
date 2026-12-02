import sys, os, pickle, time, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import block_ipm as BI
Bf, Sf, dtype = sys.argv[1], sys.argv[2], sys.argv[3]; tol=float(sys.argv[4]) if len(sys.argv)>4 else 1e-6
D=pickle.load(open(Bf,'rb')); S=pickle.load(open(Sf,'rb'))
assert np.array_equal(D['c'],S['c']) and abs(D['Aub']-S['Aub']).max()==0 and abs(D['Aeq']-S['Aeq']).max()==0
L=BI.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],S['grp'],dtype=dtype)
print('setup',round(L.t_setup,1),'s',L.info,flush=True)
sel=np.arange(len(D['LB']))
for rep in range(2):
    X,info=L.solve(D['LB'][sel],D['UB'][sel],tol=tol,reg_p=float(os.environ.get('RP','1e-8')),reg_d=float(os.environ.get('RD','1e-6')),max_it=int(os.environ.get('IT','60')))
    oe=np.abs(info['obj']-D['objref'][sel])/(1+np.abs(D['objref'][sel]))
    viol=[max(np.max(D['Aub']@x-D['bub']),np.max(np.abs(D['Aeq']@x-D['beq'])),np.max(D['LB'][s]-x),np.max(x-D['UB'][s])) for s,x in zip(sel,X)]
    print(f'{dtype} rep {rep}: wall {info["wall"]:.2f}s  iters {list(info["iters"])}\n  objerr max {oe.max():.1e}  viol max {max(viol):.1e}  err max {info["err"].max(0)}',flush=True)
print('obj',np.round(info['obj'],4)); print('ref',np.round(D['objref'][sel],4))
