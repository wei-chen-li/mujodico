"""per-iteration cost (one factor + one solve) vs batch size and config, at a realistic mid-solve state."""
import sys, os, pickle, time, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import block_ipm2 as BI, jax, jax.numpy as jnp
D=pickle.load(open(sys.argv[1],'rb')); S=pickle.load(open(sys.argv[2],'rb'))
def T(f,*a,rep=5):
    out=f(*a); jax.block_until_ready(out); t=time.perf_counter()
    for _ in range(rep): out=f(*a)
    jax.block_until_ready(out); return (time.perf_counter()-t)/rep*1e3
for fix0 in (0,1):
  for bs in (0,256):
    os.environ['IPM_BCHOL_BS']=str(bs)
    kw=dict(fixed0=(D['LB']==0).all(0)&(D['UB']==0).all(0),lb_t=D['LB'].min(0),ub_t=D['UB'].max(0)) if fix0 else {}
    L=BI.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],S['grp'],**kw)
    L._build(10,0.,1e-8,1e-6,ret_state=True); factor,ksolve,so=L._fns
    lb,ub=L.map_bounds(D['LB'],D['UB']); st,(fl_,fu_,mf)=jax.jit(jax.vmap(so,in_axes=(None,0,0)))(L.d,jnp.asarray(lb/L.dc[None]),jnp.asarray(ub/L.dc[None]))
    x,s,yG,yA,sl,su,zl,zu=st; DG=yG/s; Dx=fl_*zl/sl+fu_*zu/su
    for cell in factor.__closure__:                     # solve_one left tracers in the closure dict: restore concrete data
        if isinstance(cell.cell_contents, dict) and 'gidx' in cell.cell_contents: cell.cell_contents.update(L.d)
    fj=jax.jit(jax.vmap(factor)); kj=jax.jit(jax.vmap(ksolve))
    row=[]
    for Bn in (1,4,8,16,32,64):
        idx=np.arange(Bn)%DG.shape[0]
        f=fj(DG[idx],Dx[idx],mf[idx]); tf=T(fj,DG[idx],Dx[idx],mf[idx]); tk=T(kj,f,jnp.ones((Bn,L.n)),jnp.ones((Bn,L.me)))
        row.append(f'B{Bn}: {tf:6.1f}+{tk:4.1f} ms ({(tf+4*tk)/Bn:5.2f}/LP-it)')
        del f
    print(f'fix0={fix0} bchol={bs} nw={L.nw}: '+' | '.join(row),flush=True)
