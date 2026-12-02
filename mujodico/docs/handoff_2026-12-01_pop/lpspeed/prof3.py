"""cumulative-stage timing of BlockIPM2.factor (copy of its code with early exits)."""
import sys, os, pickle, time, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import block_ipm2 as BI, jax, jax.numpy as jnp
D=pickle.load(open(sys.argv[1],'rb')); S=pickle.load(open(sys.argv[2],'rb'))
L=BI.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],S['grp'])
L._build(12,0.,1e-8,1e-6,ret_state=True); so=L._fns[2]
lb,ub=L.map_bounds(D['LB'],D['UB']); st,(fl_,fu_,mf)=jax.jit(jax.vmap(so,in_axes=(None,0,0)))(L.d,jnp.asarray(lb/L.dc[None]),jnp.asarray(ub/L.dc[None]))
x,s,yG,yA,sl,su,zl,zu=st; DGb=yG/s; Dxb=fl_*zl/sl+fu_*zu/su
d=L.d; n,me,nw,ng,meL=L.n,L.me,L.nw,L.ng,L.meL; GS=[(g['Wg'],g['gmax'],g['P'],g['lmax'],g['M']) for g in L.groups]
tri=jax.scipy.linalg.solve_triangular; cho=lambda Lc,B: jax.scipy.linalg.cho_solve((Lc,True),B); dt=jnp.float64; reg_p,reg_d=1e-8,1e-6
pad0=lambda v: jnp.concatenate([v,jnp.zeros(1,dt)]); eye=jnp.eye(nw)
def factor(dd,DG,Dx,mfree,stop):
    mp=pad0(mfree); Dxp=pad0(Dx); mg=mfree[dd['gidx']]; mgp=pad0(mg); out=[]
    Hgg=jax.ops.segment_sum(DG[dd['prg']]*dd['pcg'],dd['pfg'],ng*ng).reshape(ng,ng); Hgg=jnp.pad(Hgg,((0,1),(0,1)))
    Cgg=jnp.zeros((ng+1,ng+1)); Qc=jnp.zeros((meL+1,ng+1)); R=jnp.zeros((meL+1,meL+1))
    for (Wg,gmax,P,lmax,M),a in zip(GS,dd['grp']):
        mw=mp[a['Widx']]; mgl=mgp[a['GL']]
        Hl=jax.ops.segment_sum(DG[a['pr']]*a['pc'],a['pf'],Wg*M*M).reshape(Wg,M,M)
        Hww=Hl[:,:nw,:nw]*mw[:,:,None]*mw[:,None,:]+jax.vmap(jnp.diag)(Dxp[a['Widx']]*mw+reg_p+(1-mw)); Hwg=Hl[:,:nw,nw:]*mw[:,:,None]*mgl[:,None,:]
        Hgg=Hgg.at[a['GL'][:,:,None],a['GL'][:,None,:]].add(Hl[:,nw:,nw:])
        if stop==1: out.append(Hww.sum()+Hwg.sum()); continue
        Al=a['Al']*mw[:,None,:]; Alg=a['Alg']*mgl[:,None,:]; Ak=a['Ak']*mw[:,None,:]
        Lw=jnp.linalg.cholesky(Hww)
        if stop==2: out.append(Lw.sum()); continue
        Linv=tri(Lw,jnp.broadcast_to(eye,Lw.shape),lower=True)
        if stop==3: out.append(Linv.sum()); continue
        Hinv=jnp.einsum('wki,wkj->wij',Linv,Linv); HiAl=jnp.einsum('wij,wlj->wil',Hinv,Al)
        Sc=jnp.linalg.cholesky(jnp.einsum('wli,wik->wlk',Al,HiAl)+reg_d*jnp.eye(lmax))
        Bt=jnp.concatenate([Hwg,jnp.swapaxes(Ak,1,2)],2); Bb=jnp.concatenate([Alg,jnp.zeros((Wg,lmax,P))],2)
        U=jnp.einsum('wij,wjm->wim',Hinv,Bt); Lam=jax.vmap(cho)(Sc,jnp.einsum('wli,wim->wlm',Al,U)-Bb); X=U-jnp.einsum('wil,wlm->wim',HiAl,Lam)
        if stop==4: out.append(X.sum()); continue
        C=jnp.einsum('wim,wik->wmk',Bt,X)+jnp.einsum('wlm,wlk->wmk',Bb,Lam)
        if stop==5: out.append(C.sum()); continue
        Cgg=Cgg.at[a['GL'][:,:,None],a['GL'][:,None,:]].add(C[:,:gmax,:gmax]); Qc=Qc.at[a['Ew'][:,:,None],a['GL'][:,None,:]].add(C[:,gmax:,:gmax]); R=R.at[a['Ew'][:,:,None],a['Ew'][:,None,:]].add(C[:,gmax:,gmax:])
    if stop<=5: return sum(out)
    Hgg=Hgg[:ng,:ng]*mg[:,None]*mg[None,:]+jnp.diag(Dx[dd['gidx']]*mg+reg_p+(1-mg)); Pm=Hgg-Cgg[:ng,:ng]; Q=dd['ALg']*mg[None,:]-Qc[:meL,:ng]; R=R[:meL,:meL]+reg_d*jnp.eye(meL)
    if stop==6: return Pm.sum()+Q.sum()+R.sum()
    Pc=jnp.linalg.cholesky(Pm)
    if stop==7: return Pc.sum()
    PiQ=cho(Pc,Q.T)
    if stop==8: return PiQ.sum()
    return jnp.linalg.cholesky(R+Q@PiQ).sum()
names=['H assembly (sparse)','+ world Cholesky','+ trsm L^-1 I','+ Hinv, local eq, U, X','+ C','+ scatter Schur','+ Cholesky P (globals)','+ P^-1 Q^T','+ N = R + Q P^-1 Q^T, Cholesky']
prev=0
for k in range(1,10):
    f=jax.jit(jax.vmap(lambda a,b,c,k=k: factor(L.d,a,b,c,k)))
    jax.block_until_ready(f(DGb,Dxb,mf)); t=time.perf_counter()
    for _ in range(5): r=f(DGb,Dxb,mf)
    jax.block_until_ready(r); tt=(time.perf_counter()-t)/5*1e3; print(f'  {names[k-1]:36s} cum {tt:7.2f} ms  (+{tt-prev:6.2f})',flush=True); prev=tt
