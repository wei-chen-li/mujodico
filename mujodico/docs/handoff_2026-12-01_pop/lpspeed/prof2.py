import sys, os, pickle, time, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import block_ipm2 as BI, jax, jax.numpy as jnp
D=pickle.load(open(sys.argv[1],'rb')); S=pickle.load(open(sys.argv[2],'rb'))
L=BI.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],S['grp'],verbose=True)
L._build(12,0.,1e-8,1e-6,ret_state=True); factor,ksolve,so=L._fns
lb,ub=L.map_bounds(D['LB'],D['UB']); LB=jnp.asarray(lb/L.dc[None]); UB=jnp.asarray(ub/L.dc[None])
st,(fl_,fu_,mf)=jax.jit(jax.vmap(so,in_axes=(None,0,0)))(L.d,LB,UB)
x,s,yG,yA,sl,su,zl,zu=st; DG=yG/s; Dx=fl_*zl/sl+fu_*zu/su
def T(name,f,*a,rep=5):
    f=jax.jit(f); out=f(*a); jax.block_until_ready(out); t=time.perf_counter()
    for _ in range(rep): out=f(*a)
    jax.block_until_ready(out); print(f'  {name:40s} {(time.perf_counter()-t)/rep*1e3:8.2f} ms',flush=True); return out
def fac_v(dd,DG,Dx,mf):
    L._fns[2]  # closure d needs dd: emulate solve_one's d.update
    return jax.vmap(lambda a,b,c: factor(a,b,c))(DG,Dx,mf)
# solve_one updates closure dict d with traced data; do the same here
import types
dref=L._build.__code__  # noop
L._build(12,0.,1e-8,1e-6); factor,ksolve,_=L._fns
fac=T('factor (whole batch)',jax.vmap(factor),DG,Dx,mf)
xi=jnp.ones_like(x); r2=jnp.ones((x.shape[0],L.me))
T('ksolve (one solve, whole batch)',jax.vmap(ksolve),fac,xi,r2)
