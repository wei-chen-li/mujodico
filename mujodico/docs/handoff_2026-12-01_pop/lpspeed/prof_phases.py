"""per-phase timing of one block-IPM Newton step (batched over all distinct LPs), at a realistic mid-solve state."""
import sys, os, pickle, time, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import block_ipm as BI, jax, jax.numpy as jnp
D=pickle.load(open(sys.argv[1],'rb')); S=pickle.load(open(sys.argv[2],'rb')); K=int(sys.argv[3]) if len(sys.argv)>3 else 12
L=BI.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],S['grp'],dtype='float64')
print(L.info)
L._build(K,0.,1e-8,1e-6,ret_state=True); so=L._fns[2]
LB=jnp.asarray(D['LB']/L.dc[None]); UB=jnp.asarray(D['UB']/L.dc[None]); Bn=LB.shape[0]
st,(fl_,fu_,mf)=jax.jit(jax.vmap(so,in_axes=(None,0,0)))(L.d,LB,UB)
x,s,yG,yA,sl,su,zl,zu=st; DG=yG/s; Dx=fl_*zl/sl+fu_*zu/su
d=L.d; n,mG,me,W,nw,ng,P=L.n,L.mG,L.me,L.W,L.nw,L.ng,L.P; tri=jax.scipy.linalg.solve_triangular; reg_p,reg_d=1e-8,1e-6
def T(name,f,*a,rep=5):
    f=jax.jit(f); out=f(*a); jax.block_until_ready(out)
    t=time.perf_counter()
    for _ in range(rep): out=f(*a)
    jax.block_until_ready(out); dt=(time.perf_counter()-t)/rep*1e3; print(f'  {name:34s} {dt:8.2f} ms'); return out
V=lambda f: jax.vmap(f)
def hfull(DG):
    DGp=jnp.concatenate([DG,jnp.zeros(1)]); dw=DGp[d['Rw']]; return jnp.einsum('wrk,wr,wrl->wkl',d['Gw'],dw,d['Gw'])
Hf=T('H assembly (dense einsum)',V(hfull),DG)
def blocks(Hf,Dx,mf):
    mp=jnp.concatenate([mf,jnp.zeros(1)]); Dxp=jnp.concatenate([Dx,jnp.zeros(1)]); mw=mp[d['Widx']]; mg=mf[d['gidx']]
    Hww=Hf[:,:nw,:nw]*mw[:,:,None]*mw[:,None,:]+jax.vmap(jnp.diag)(Dxp[d['Widx']]*mw+reg_p+(1-mw))
    Hwg=Hf[:,:nw,nw:]*mw[:,:,None]*mg[None,None,:]
    K=jnp.concatenate([Hwg,jnp.swapaxes(d['Aw']*mw[:,None,:],1,2)],2); return Hww,K
Hww,Kc=T('mask + build K',V(blocks),Hf,Dx,mf)
Lw=T('world Cholesky (W x nw^3)',V(jnp.linalg.cholesky),Hww)
F=T('trsm F = L^-1 K',V(lambda L_,K_: tri(L_,K_,lower=True)),Lw,Kc)
C=T('C = F^T F',V(lambda F_: jnp.einsum('wki,wkj->wij',F_,F_)),F)
def assemble(C):
    Q=jnp.zeros((me+1,ng)).at[d['Ew']].add(-jnp.swapaxes(C[:,:ng,ng:],1,2))[:me]
    R=jnp.zeros((me+1,me+1)).at[d['Ew'][:,:,None],d['Ew'][:,None,:]].add(C[:,ng:,ng:])[:me,:me]
    return Q,R,C[:,:ng,:ng].sum(0)
Q,R,Cg=T('scatter Q, R (Schur assembly)',V(assemble),C)
def schur(Q,R,Cg):
    Pc=jnp.linalg.cholesky(jnp.eye(ng)*10+Cg*0); PiQT=jax.scipy.linalg.cho_solve((Pc,True),Q.T); return jnp.linalg.cholesky(R+reg_d*jnp.eye(me)+Q@PiQT)
T('P, N Cholesky (me^3)',V(schur),Q,R,Cg)
def sparse_ops(x,yG):
    Gx=jax.ops.segment_sum(d['Gv']*x[d['Gc']],d['Gr'],mG); GTy=jax.ops.segment_sum(d['Gv']*yG[d['Gr']],d['Gc'],n); return Gx.sum()+GTy.sum()
T('one Gx + G^T y (sparse)',V(sparse_ops),x,yG)
print('nnz per G row: max',int(np.diff(L.d['Gr'].__array__().searchsorted(np.arange(mG+1))).max()))
