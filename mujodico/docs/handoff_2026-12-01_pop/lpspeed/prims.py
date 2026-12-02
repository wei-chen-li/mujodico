import time, numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
def T(name,f,*a,rep=10):
    f=jax.jit(f); out=f(*a); jax.block_until_ready(out); t=time.perf_counter()
    for _ in range(rep): out=f(*a)
    jax.block_until_ready(out); print(f'  {name:45s} {(time.perf_counter()-t)/rep*1e3:8.2f} ms',flush=True)
for Bn,nw,m in [(780,255,217),(1170,312,276)]:
    print('batch',Bn,'nw',nw,'m',m)
    A=np.random.default_rng(0).standard_normal((Bn,nw,nw)); H=jnp.asarray(A@A.transpose(0,2,1)/nw+np.eye(nw)); Bt=jnp.asarray(np.random.default_rng(1).standard_normal((Bn,nw,m)))
    L=jnp.linalg.cholesky(H)
    T('cholesky',jnp.linalg.cholesky,H)
    T('trsm L^-1 I',lambda L: jax.scipy.linalg.solve_triangular(L,jnp.broadcast_to(jnp.eye(nw),L.shape),lower=True),L)
    T('trsm L^-1 Bt (m rhs)',lambda L,B: jax.scipy.linalg.solve_triangular(L,B,lower=True),L,Bt)
    T('GEMM Linv^T Linv (nw^3)',lambda X: jnp.einsum('wki,wkj->wij',X,X),L)
    T('GEMM Hinv Bt',lambda X,B: jnp.einsum('wij,wjm->wim',X,B),H,Bt)
    T('GEMM Bt^T X',lambda B,X: jnp.einsum('wim,wik->wmk',B,X),Bt,Bt)
    T('jnp.linalg.inv',jnp.linalg.inv,H)
    def blocked_chol(H,bs=64):
        # right-looking blocked Cholesky with GEMM updates (python-unrolled)
        n=H.shape[-1]; Lc=jnp.zeros_like(H); A=H
        for k in range(0,n,bs):
            e=min(k+bs,n); Akk=A[:,k:e,k:e]; Lkk=jnp.linalg.cholesky(Akk); Lc=Lc.at[:,k:e,k:e].set(Lkk)
            if e<n:
                Lik=jax.scipy.linalg.solve_triangular(Lkk,jnp.swapaxes(A[:,e:,k:e],1,2),lower=True); Lik=jnp.swapaxes(Lik,1,2)
                Lc=Lc.at[:,e:,k:e].set(Lik); A=A.at[:,e:,e:].add(-jnp.einsum('wik,wjk->wij',Lik,Lik))
        return Lc
    T('blocked cholesky bs64',blocked_chol,H)
