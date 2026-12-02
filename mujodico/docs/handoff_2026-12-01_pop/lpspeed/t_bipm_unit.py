import sys, os, numpy as np, scipy.sparse as sp
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
os.environ['JAX_PLATFORMS']='cpu'
import block_ipm as BI, jax.numpy as jnp
rng=np.random.default_rng(0); W,nw,ng=3,4,2; n=W*nw+ng
grp=np.r_[np.repeat(np.arange(W),nw),-np.ones(ng,int)]; rng.shuffle(grp)
rows=[]
for w in range(W):
    for _ in range(6):
        r=np.zeros(n); cols=np.nonzero(grp==w)[0]; r[rng.choice(cols,2,replace=False)]=rng.standard_normal(2)
        if rng.random()<0.5: r[rng.choice(np.nonzero(grp<0)[0])]=rng.standard_normal()
        rows.append(r)
rows.append(np.where(grp<0,1.,0.))
G=np.array(rows); h=rng.standard_normal(len(G))
Aeq=[]
for _ in range(4):
    r=np.zeros(n); r[rng.choice(n,3,replace=False)]=rng.standard_normal(3); Aeq.append(r)
A=np.array(Aeq); b=rng.standard_normal(len(A)); c=rng.standard_normal(n)
L=BI.BlockIPM(c,sp.csr_matrix(G),h,sp.csr_matrix(A),b,grp,dtype='float64',scale=0)
L._build(10,1e-8,1e-9,1e-9); factor,ksolve,_=L._fns
DG=rng.random(len(G))+0.1; Dx=rng.random(n); mfree=np.ones(n); mfree[3]=0
fac=factor(jnp.asarray(DG),jnp.asarray(Dx),jnp.asarray(mfree))
xi=rng.standard_normal(n); r2=rng.standard_normal(len(A))
dx,v=ksolve(fac,jnp.asarray(xi),jnp.asarray(r2))
M=np.diag(mfree); H=M@(G.T@np.diag(DG)@G+np.diag(Dx)+1e-9*np.eye(n))@M+np.diag(1-mfree)
Am=A@M; K=np.block([[H,Am.T],[Am,-1e-9*np.eye(len(A))]]); sol=np.linalg.solve(K,np.r_[xi*mfree,r2])
print('dx err',np.abs(np.asarray(dx)-sol[:n]).max(),'v err',np.abs(np.asarray(v)-sol[n:]).max(), 'scale',np.abs(sol).max())
from scipy.optimize import linprog
x0=rng.standard_normal(n); h=G@x0-rng.random(len(G)); b=A@x0     # feasible
for bnd in ['box','mixed']:
    lb=-5*np.ones(n); ub=5*np.ones(n)
    if bnd=='mixed': lb[::3]=-np.inf; ub[1::3]=np.inf; lb[2]=ub[2]=x0[2]; lb[5]=0; ub[5]=np.inf
    if bnd=='mixed': lb[5]=min(0,x0[5])
    r=linprog(c,A_ub=-G,b_ub=-h,A_eq=A,b_eq=b,bounds=np.c_[lb,ub],method='highs')
    L=BI.BlockIPM(c,sp.csr_matrix(G),h,sp.csr_matrix(A),b,grp,dtype='float64',scale=0)
    x,info=L.solve(lb[None],ub[None],tol=1e-8)
    print(bnd,'highs',r.status,r.fun,'ipm',info['obj'],info['err'],info['iters'])
    L=BI.BlockIPM(c,sp.csr_matrix(G),h,sp.csr_matrix(A),b,grp,dtype='float64',scale=10)
    x,info=L.solve(lb[None],ub[None],tol=1e-8); print('   scaled ipm',info['obj'],info['err'],info['iters'])
