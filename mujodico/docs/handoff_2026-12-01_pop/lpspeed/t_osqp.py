import sys, pickle, time, numpy as np, scipy.sparse as sp
D=pickle.load(open(sys.argv[1],'rb')); stages=[int(s) for s in sys.argv[2].split(',')]; eps=float(sys.argv[3])
c,Aub,bub,Aeq,beq,LB,UB=[D[k] for k in 'c Aub bub Aeq beq LB UB'.split()]; n=len(c)
import osqp, clarabel
for k in stages:
    A=sp.vstack([Aub,Aeq,sp.eye(n)]).tocsc()
    l=np.r_[-np.inf*np.ones(Aub.shape[0]),beq,LB[k]]; u=np.r_[bub,beq,UB[k]]
    m=osqp.OSQP(); m.setup(P=sp.csc_matrix((n,n)),q=c,A=A,l=l,u=u,eps_abs=eps,eps_rel=eps,max_iter=200000,verbose=False,polishing=True,adaptive_rho=True)
    t=time.perf_counter(); r=m.solve(); 
    x=r.x; viol=max(np.max(Aub@x-bub), np.max(abs(Aeq@x-beq)), np.max(LB[k]-x), np.max(x-UB[k]))
    print(f'osqp stage {k}: {time.perf_counter()-t:.2f}s iters {r.info.iter} status {r.info.status} obj {c@x:.4f} maxviol {viol:.1e} polish {r.info.status_polish}',flush=True)
    # clarabel
    fixed=LB[k]==UB[k]
    Ac=sp.vstack([Aeq, sp.eye(n,format='csr')[fixed], Aub, -sp.eye(n,format='csr')[~fixed & np.isfinite(LB[k])], sp.eye(n,format='csr')[~fixed & np.isfinite(UB[k])]]).tocsc()
    bc=np.r_[beq, LB[k][fixed], bub, -LB[k][~fixed & np.isfinite(LB[k])], UB[k][~fixed & np.isfinite(UB[k])]]
    neq=Aeq.shape[0]+fixed.sum()
    st=clarabel.DefaultSettings(); st.verbose=False
    t=time.perf_counter(); s=clarabel.DefaultSolver(sp.csc_matrix((n,n)),c,Ac,bc,[clarabel.ZeroConeT(int(neq)),clarabel.NonnegativeConeT(Ac.shape[0]-int(neq))],st); r=s.solve()
    print(f'clarabel stage {k}: {time.perf_counter()-t:.2f}s iters {r.iterations} {r.status} obj {r.obj_val:.4f}',flush=True)
