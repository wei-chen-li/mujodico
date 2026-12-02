"""Batched first-order LP solver (restarted PDHG, PDLP-style) in JAX for the stage LPs of the SA-1 wrench LP.

Structure exploited: for one seed, every stage LP (time step) has the SAME constraint matrix, cost and right-hand side;
only the variable bounds differ (reach: which regions are available yet; rest: whether the supports can push). So the
batch is one sparse matrix K applied to B iterates at once (sparse x dense on the GPU), and every stage gets its own step
weight, restart state and stopping test.

Problem form: min c'x  s.t.  G x >= h,  A x = b,  l <= x <= u   (K = [G; A], q = [h; b], duals y_G >= 0, y_A free).
Method: diagonal preconditioning (Ruiz x 10, then Pock-Chambolle alpha = 1); PDHG with eta = 0.9 / ||K|| (power iteration)
and primal weight omega (tau = eta / omega, sigma = eta omega); every `chunk` iterations the averaged and current iterates
are scored by the relative KKT error, the better one becomes the candidate, and a stage restarts from it when its KKT error
fell below `beta` x its value at the last restart (primal weight updated from the movement since the last restart, with
smoothing 0.5). Stop per stage at relative KKT error `tol` (primal residual, dual residual, duality gap).

Integration with wrench_lp.wrench_lp_sa1 (unchanged): pass 1 runs the builder with scipy's linprog replaced by a capture,
the batched solve runs, pass 2 runs the builder again with linprog replaced by a function returning the stored solution,
so the builder's own post-processing produces the usual result dicts.
"""
import time
import numpy as np


# ------------------------------------------------------------------------------------------------- capture / replay hooks
class _Res:
    def __init__(self, x, fun):
        self.x = x; self.fun = fun; self.status = 0; self.message = 'pdhg'; self.success = True


def capture(builder_calls):
    """run each builder call with linprog captured; returns per call (c, A_ub, b_ub, A_eq, b_eq, lb, ub)."""
    import scipy.optimize as so
    orig = so.linprog; out = []
    def fake(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, **kw):
        bb = np.asarray(bounds, float); lb, ub = bb[:, 0], bb[:, 1]
        out.append((np.asarray(c, float), A_ub, np.asarray(b_ub, float), A_eq, np.asarray(b_eq, float), lb, ub))
        return _Res(np.zeros(len(c)), 0.0)
    so.linprog = fake
    try:
        for f in builder_calls: f()
    finally:
        so.linprog = orig
    return out


def replay(builder_calls, xs):
    import scipy.optimize as so
    orig = so.linprog; it = iter(xs); res = []
    so.linprog = lambda c, *a, **k: (lambda x: _Res(x, float(np.dot(c, x))))(next(it))
    try:
        for f in builder_calls: res.append(f())
    finally:
        so.linprog = orig
    return res


# ------------------------------------------------------------------------------------------------------------- the solver
def pdhg_batch(c, G, h, A, b, LB, UB, tol=1e-4, max_iter=20000, chunk=64, beta=0.2, ruiz=10, verbose=False):
    """c (n,), G (mg x n) sparse, h, A (me x n) sparse, b; LB, UB (B, n). Returns X (B, n), info."""
    import jax, jax.numpy as jnp
    import scipy.sparse as sp
    jax.config.update('jax_enable_x64', False)
    t0 = time.perf_counter()
    K = sp.vstack([sp.csr_matrix(G) if G is not None else sp.csr_matrix((0, len(c))),
                   sp.csr_matrix(A) if A is not None else sp.csr_matrix((0, len(c)))]).tocsr()
    q = np.concatenate([h if G is not None else np.zeros(0), b if A is not None else np.zeros(0)]); mG = 0 if G is None else G.shape[0]
    m, n = K.shape
    # ---- preconditioning (Ruiz, then Pock-Chambolle alpha = 1)
    dr = np.ones(m); dc = np.ones(n); Ks = K.copy().tocsr()
    for _ in range(ruiz):
        ra = np.sqrt(np.maximum(abs(Ks).max(1).toarray().ravel(), 1e-12)); ca = np.sqrt(np.maximum(abs(Ks).max(0).toarray().ravel(), 1e-12))
        Ks = sp.diags(1 / ra) @ Ks @ sp.diags(1 / ca); dr /= ra; dc /= ca
    rs = np.sqrt(np.maximum(np.asarray(abs(Ks).sum(1)).ravel(), 1e-12)); cs = np.sqrt(np.maximum(np.asarray(abs(Ks).sum(0)).ravel(), 1e-12))
    Ks = (sp.diags(1 / rs) @ Ks @ sp.diags(1 / cs)).tocoo(); dr /= rs; dc /= cs
    cS = c * dc; qS = q * dr; LBs = LB / dc; UBs = UB / dc
    rows = jnp.asarray(Ks.row, jnp.int32); cols = jnp.asarray(Ks.col, jnp.int32); vals = jnp.asarray(Ks.data, jnp.float32)
    def Kx(X):  return jax.ops.segment_sum(vals[:, None] * X[cols], rows, m)      # (m, B)
    def KTy(Y): return jax.ops.segment_sum(vals[:, None] * Y[rows], cols, n)      # (n, B)
    # ---- operator norm (power iteration)
    v = jnp.asarray(np.random.default_rng(0).standard_normal((n, 1)), jnp.float32)
    for _ in range(60):
        v = KTy(Kx(v)); v = v / jnp.linalg.norm(v)
    eta = 0.9 / float(jnp.sqrt(jnp.linalg.norm(KTy(Kx(v)))))
    Bn = LB.shape[0]
    cJ = jnp.asarray(cS, jnp.float32)[:, None]; qJ = jnp.asarray(qS, jnp.float32)[:, None]
    L = jnp.asarray(LBs.T, jnp.float32); U = jnp.asarray(UBs.T, jnp.float32)
    isG = jnp.arange(m)[:, None] < mG
    nc, nq = float(np.linalg.norm(cS)), float(np.linalg.norm(qS))
    w0 = nc / nq if nc > 1e-9 and nq > 1e-9 else 1.0

    def kkt(X, Y):
        r = qJ - Kx(X); pres = jnp.where(isG, jnp.maximum(r, 0), r)            # G x >= h violated where r > 0
        lam = cJ - KTy(Y)
        lam_ok = jnp.where(jnp.isfinite(L) & jnp.isfinite(U), lam, jnp.where(jnp.isfinite(L), jnp.maximum(lam, 0),
                           jnp.where(jnp.isfinite(U), jnp.minimum(lam, 0), 0.0)))
        dres = lam - lam_ok
        pobj = (cJ * X).sum(0)
        dobj = (qJ * Y).sum(0) + jnp.where(jnp.isfinite(L), L, 0.0).__mul__(jnp.maximum(lam_ok, 0)).sum(0) \
               - jnp.where(jnp.isfinite(U), U, 0.0).__mul__(jnp.maximum(-lam_ok, 0)).sum(0)
        e = jnp.stack([jnp.linalg.norm(pres, axis=0) / (1 + nq), jnp.linalg.norm(dres, axis=0) / (1 + nc),
                       jnp.abs(pobj - dobj) / (1 + jnp.abs(pobj) + jnp.abs(dobj))])
        return e.max(0), e

    @jax.jit
    def run_chunk(X, Y, Xs, Ys, cnt, w):
        tau = eta / w; sig = eta * w
        def body(_, s):
            X, Y, Xs, Ys = s
            Xn = jnp.clip(X - tau[None] * (cJ - KTy(Y)), L, U)
            Yn = Y + sig[None] * (qJ - Kx(2 * Xn - X)); Yn = jnp.where(isG, jnp.maximum(Yn, 0), Yn)
            return Xn, Yn, Xs + Xn, Ys + Yn
        X, Y, Xs, Ys = jax.lax.fori_loop(0, chunk, body, (X, Y, Xs, Ys))
        return X, Y, Xs, Ys, cnt + chunk

    kkt_j = jax.jit(kkt)
    X = jnp.clip(jnp.zeros((n, Bn), jnp.float32), L, U); Y = jnp.zeros((m, Bn), jnp.float32)
    Xs = jnp.zeros_like(X); Ys = jnp.zeros_like(Y); cnt = jnp.zeros(Bn, jnp.float32); w = jnp.full(Bn, w0, jnp.float32)
    pdhg_batch._prev = None
    Xr, Yr = X, Y; er = kkt_j(X, Y)[0]; done = jnp.zeros(Bn, bool); it = 0; nrest = np.zeros(Bn, int)
    best_X, best_Y = X, Y
    while it < max_iter:
        X, Y, Xs, Ys, cnt = run_chunk(X, Y, Xs, Ys, cnt, w); it += chunk
        Xa, Ya = Xs / cnt[None], Ys / cnt[None]
        ec, _ = kkt_j(X, Y); ea, _ = kkt_j(Xa, Ya)
        use_a = ea < ec; Xc = jnp.where(use_a[None], Xa, X); Yc = jnp.where(use_a[None], Ya, Y); e = jnp.minimum(ea, ec)
        newly = (e <= tol) & ~done
        best_X = jnp.where(newly[None], Xc, best_X); best_Y = jnp.where(newly[None], Yc, best_Y); done = done | (e <= tol)
        # PDLP restart rules: sufficient decay (beta), necessary decay (0.8) without progress since the last check, artificial
        # (iterations since the last restart >= 0.36 x all iterations)
        since = np.asarray(cnt); prev_e = getattr(pdhg_batch, '_prev', None)
        noprog = (e > prev_e) if prev_e is not None and prev_e.shape == e.shape else jnp.zeros_like(done)
        rest = ((e <= beta * er) | ((e <= 0.8 * er) & noprog) | jnp.asarray(since >= 0.36 * it)) & ~done
        pdhg_batch._prev = e
        if bool(rest.any()):
            dx = jnp.linalg.norm(Xc - Xr, axis=0); dy = jnp.linalg.norm(Yc - Yr, axis=0)
            wn = jnp.where((dx > 1e-10) & (dy > 1e-10), jnp.exp(0.5 * jnp.log(dy / jnp.maximum(dx, 1e-10)) + 0.5 * jnp.log(w)), w)
            w = jnp.where(rest, wn, w)
            X = jnp.where(rest[None], Xc, X); Y = jnp.where(rest[None], Yc, Y)
            Xr = jnp.where(rest[None], Xc, Xr); Yr = jnp.where(rest[None], Yc, Yr); er = jnp.where(rest, e, er)
            Xs = jnp.where(rest[None], 0, Xs); Ys = jnp.where(rest[None], 0, Ys); cnt = jnp.where(rest, 0, cnt)
            nrest += np.asarray(rest)
        if verbose and it % (chunk * 20) == 0:
            comp = np.asarray(kkt_j(Xc, Yc)[1]).max(1)
            print(f'  it {it}  kkt max {float(e.max()):.2e} (primal {comp[0]:.1e} dual {comp[1]:.1e} gap {comp[2]:.1e})  done {int(done.sum())}/{Bn}  restarts {int(nrest.sum())}  w {float(w.mean()):.2e}', flush=True)
        if bool(done.all()): break
    best_X = jnp.where(done[None], best_X, jnp.where((ea < ec)[None], Xa, X))
    Xo = np.asarray(best_X).T * dc[None]
    e_fin = np.asarray(kkt_j(jnp.asarray((Xo / dc[None]).T, jnp.float32), jnp.where(done[None], best_Y, Y))[0])
    return Xo, dict(iters=it, done=np.asarray(done), kkt=e_fin, restarts=nrest, wall=time.perf_counter() - t0, n=n, m=m, nnz=Ks.nnz)


def solve_stages(c, A_ub, b_ub, A_eq, b_eq, LB, UB, **kw):
    """stage LPs in scipy form (A_ub x <= b_ub) with shared matrices: -> pdhg_batch form (G x >= h with G = -A_ub)."""
    import scipy.sparse as sp
    G = -sp.csr_matrix(A_ub) if A_ub is not None and A_ub.shape[0] else None
    h = -np.asarray(b_ub) if G is not None else None
    A = sp.csr_matrix(A_eq) if A_eq is not None and A_eq.shape[0] else None
    return pdhg_batch(np.asarray(c, float), G, h, A, np.asarray(b_eq) if A is not None else None, LB, UB, **kw)
