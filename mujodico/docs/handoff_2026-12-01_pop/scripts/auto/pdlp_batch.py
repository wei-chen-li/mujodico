"""Batched first-order LP solver for LPs that share (c, K, q) and differ only in variable bounds.

    min c'x  s.t.  G x >= h,  A x = b,  LB[s] <= x <= UB[s]      for s = 0..B-1

The stage LPs of the SA-1 wrench LP (lp.py) have exactly this form: the matrix, cost and rhs are identical across stages
AND seeds of a task (verified 2026-12-01); only reach / rest bounds differ. So one preconditioned operator serves the
whole batch, X is (n, B), and every iteration is two sparse x dense products.

Methods
  'pdlp'  : restarted averaged PDHG (PDLP restart rules), as gpu_lp.py
  'halpern': reflected restarted Halpern PDHG (Lu & Yang 2024, cuPDLP-x): z+ = (k+1)/(k+2) ((1+g) T z - g z) + z0/(k+2),
            restarts on the fixed-point residual, PID-free primal weight update at restarts.
Precision: dtype float32 or float64 (iterates and operator).  KKT is measured in the ORIGINAL (unscaled) space.
"""
import time
import numpy as np
import scipy.sparse as sp


def precondition(K, c, q, ruiz=10, pc=True, bound_obj=True):
    m, n = K.shape; dr = np.ones(m); dc = np.ones(n); Ks = sp.csr_matrix(K, dtype=np.float64)
    for _ in range(ruiz):
        ra = np.sqrt(np.maximum(abs(Ks).max(1).toarray().ravel(), 1e-12)); ca = np.sqrt(np.maximum(abs(Ks).max(0).toarray().ravel(), 1e-12))
        Ks = sp.diags(1 / ra) @ Ks @ sp.diags(1 / ca); dr /= ra; dc /= ca
    if pc:
        rs = np.sqrt(np.maximum(np.asarray(abs(Ks).sum(1)).ravel(), 1e-12)); cs = np.sqrt(np.maximum(np.asarray(abs(Ks).sum(0)).ravel(), 1e-12))
        Ks = sp.diags(1 / rs) @ Ks @ sp.diags(1 / cs); dr /= rs; dc /= cs
    return Ks.tocsr(), dr, dc


class BatchLP:
    def __init__(self, c, G, h, A, b, dtype='float32', ruiz=10, backend='segment', crit='abs', pc=True):
        self.crit = crit
        import jax
        jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp
        self.dt = jnp.float32 if dtype == 'float32' else jnp.float64
        n = len(c); G = sp.csr_matrix((0, n)) if G is None else sp.csr_matrix(G); A = sp.csr_matrix((0, n)) if A is None else sp.csr_matrix(A)
        h = np.zeros(0) if h is None else np.asarray(h, float); b = np.zeros(0) if b is None else np.asarray(b, float)
        K = sp.vstack([G, A]).tocsr(); q = np.concatenate([h, b]); self.mG = G.shape[0]; self.m, self.n = K.shape
        self.K0, self.c0, self.q0 = K, np.asarray(c, float), q
        Ks, self.dr, self.dc = precondition(K, c, q, ruiz, pc)
        self.Ks = Ks; self.cS = self.c0 * self.dc; self.qS = q * self.dr
        dt = self.dt
        Kc = Ks.tocoo(); KTc = Ks.T.tocsr().tocoo()
        self.rows = jnp.asarray(Kc.row, jnp.int32); self.cols = jnp.asarray(Kc.col, jnp.int32); self.vals = jnp.asarray(Kc.data, dt)
        # original-space operator for the KKT check (float64 always)
        K0c = K.tocoo(); self.r0 = jnp.asarray(K0c.row, jnp.int32); self.c0i = jnp.asarray(K0c.col, jnp.int32); self.v0 = jnp.asarray(K0c.data, jnp.float64)
        m, n = self.m, self.n
        rows, cols, vals = self.rows, self.cols, self.vals
        if backend == 'bcsr':
            from jax.experimental import sparse as jsp
            Kb = jsp.BCSR.from_scipy_sparse(Ks.astype(np.float64 if dt == jnp.float64 else np.float32))
            KTb = jsp.BCSR.from_scipy_sparse(Ks.T.tocsr().astype(np.float64 if dt == jnp.float64 else np.float32))
            self.Kx = lambda X: Kb @ X; self.KTy = lambda Y: KTb @ Y
        else:
            self.Kx = lambda X: jax.ops.segment_sum(vals[:, None] * X[cols], rows, m, indices_are_sorted=True)
            KTr = jnp.asarray(KTc.row, jnp.int32); KTcol = jnp.asarray(KTc.col, jnp.int32); KTv = jnp.asarray(KTc.data, dt)
            self.KTy = lambda Y: jax.ops.segment_sum(KTv[:, None] * Y[KTcol], KTr, n, indices_are_sorted=True)
        v = jnp.asarray(np.random.default_rng(0).standard_normal((n, 1)), jnp.float64)
        Kx64 = lambda X: jax.ops.segment_sum(jnp.asarray(Kc.data)[:, None] * X[jnp.asarray(Kc.col)], jnp.asarray(Kc.row), m)
        KTy64 = lambda Y: jax.ops.segment_sum(jnp.asarray(Kc.data)[:, None] * Y[jnp.asarray(Kc.row)], jnp.asarray(Kc.col), n)
        for _ in range(100):
            v = KTy64(Kx64(v)); nv = jnp.linalg.norm(v); v = v / nv
        self.normK = float(np.sqrt(float(nv)))

    # ------------------------------------------------------------------------------------------------------------ KKT
    def kkt(self, X, Y, LB, UB):
        """X (n,B), Y (m,B) in ORIGINAL space; returns (B,) max of the three relative errors and the (3,B) parts."""
        import jax, jax.numpy as jnp
        X = X.astype(jnp.float64); Y = Y.astype(jnp.float64)
        Kx = jax.ops.segment_sum(self.v0[:, None] * X[self.c0i], self.r0, self.m)
        KTy = jax.ops.segment_sum(self.v0[:, None] * Y[self.r0], self.c0i, self.n)
        q = jnp.asarray(self.q0)[:, None]; c = jnp.asarray(self.c0)[:, None]
        r = q - Kx; isG = (jnp.arange(self.m) < self.mG)[:, None]
        pres = jnp.where(isG, jnp.maximum(r, 0), r)
        Yp = jnp.where(isG, jnp.maximum(Y, 0), Y)
        lam = c - KTy
        fl, fu = jnp.isfinite(LB), jnp.isfinite(UB)
        lp = jnp.where(fl, jnp.maximum(lam, 0), 0.); lm = jnp.where(fu, jnp.maximum(-lam, 0), 0.)
        dres = lam - (lp - lm)
        pobj = (c * X).sum(0); dobj = (q * Yp).sum(0) + (jnp.where(fl, LB, 0.) * lp).sum(0) - (jnp.where(fu, UB, 0.) * lm).sum(0)
        nq, nc = float(np.linalg.norm(self.q0)), float(np.linalg.norm(self.c0))
        if self.crit == 'abs':      # inf-norm primal violation (original units), relative dual residual, relative gap
            e = jnp.stack([jnp.abs(pres).max(0), jnp.linalg.norm(dres, axis=0) / (1 + nc),
                           jnp.abs(pobj - dobj) / (1 + jnp.abs(pobj) + jnp.abs(dobj))])
        else:
            e = jnp.stack([jnp.linalg.norm(pres, axis=0) / (1 + nq), jnp.linalg.norm(dres, axis=0) / (1 + nc),
                           jnp.abs(pobj - dobj) / (1 + jnp.abs(pobj) + jnp.abs(dobj))])
        return e.max(0), e, pobj

    # ---------------------------------------------------------------------------------------------------------- solve
    def solve(self, LB, UB, method='halpern', tol=1e-4, max_iter=50000, chunk=64, reflect=1.0, eta_frac=0.99,
              beta_suff=0.2, beta_nec=0.8, beta_art=0.36, theta=0.5, verbose=0, X0=None, Y0=None):
        import jax, jax.numpy as jnp
        dt = self.dt; t0 = time.perf_counter()
        LB = np.atleast_2d(LB); UB = np.atleast_2d(UB); Bn = LB.shape[0]
        Ls = jnp.asarray((LB / self.dc[None]).T, dt); Us = jnp.asarray((UB / self.dc[None]).T, dt)
        LB64 = jnp.asarray(LB.T); UB64 = jnp.asarray(UB.T)
        cJ = jnp.asarray(self.cS, dt)[:, None]; qJ = jnp.asarray(self.qS, dt)[:, None]
        isG = (jnp.arange(self.m) < self.mG)[:, None]
        eta = eta_frac / self.normK
        nc, nq = np.linalg.norm(self.cS), np.linalg.norm(self.qS)
        w0 = nc / nq if nc > 1e-9 and nq > 1e-9 else 1.0
        Kx, KTy = self.Kx, self.KTy
        dc = jnp.asarray(self.dc, jnp.float64)[:, None]; dr = jnp.asarray(self.dr, jnp.float64)[:, None]

        def T(X, Y, w):
            tau = (eta / w)[None].astype(dt); sig = (eta * w)[None].astype(dt)
            Xn = jnp.clip(X - tau * (cJ - KTy(Y)), Ls, Us)
            Yn = Y + sig * (qJ - Kx(2 * Xn - X)); Yn = jnp.where(isG, jnp.maximum(Yn, 0), Yn)
            return Xn, Yn

        if method == 'halpern':
            @jax.jit
            def run_chunk(X, Y, X0_, Y0_, kk, w):
                def body(_, s):
                    X, Y, kk = s
                    Tx, Ty = T(X, Y, w)
                    a = ((kk + 1) / (kk + 2)).astype(dt)[None]; bco = (1 / (kk + 2)).astype(dt)[None]
                    Xn = a * ((1 + reflect) * Tx - reflect * X) + bco * X0_
                    Yn = a * ((1 + reflect) * Ty - reflect * Y) + bco * Y0_
                    return Xn, Yn, kk + 1
                X, Y, kk = jax.lax.fori_loop(0, chunk, body, (X, Y, kk))
                Tx, Ty = T(X, Y, w)                                  # candidate = T(z) (feasible w.r.t. bounds)
                dx = Tx - X; dy = Ty - Y
                fpr = jnp.sqrt(w * (dx ** 2).sum(0) + (dy ** 2).sum(0) / w)
                return X, Y, kk, Tx, Ty, fpr
        else:
            @jax.jit
            def run_chunk(X, Y, Xs, Ys, kk, w):
                def body(_, s):
                    X, Y, Xs, Ys = s
                    Xn, Yn = T(X, Y, w)
                    return Xn, Yn, Xs + Xn, Ys + Yn
                X, Y, Xs, Ys = jax.lax.fori_loop(0, chunk, body, (X, Y, Xs, Ys))
                return X, Y, Xs, Ys, kk + chunk

        kkt_j = jax.jit(lambda Xs_, Ys_: self.kkt(Xs_.astype(jnp.float64) * dc, Ys_.astype(jnp.float64) * dr, LB64, UB64))
        X = jnp.clip(jnp.zeros((self.n, Bn), dt), Ls, Us) if X0 is None else jnp.asarray(X0 / self.dc[:, None], dt)
        Y = jnp.zeros((self.m, Bn), dt) if Y0 is None else jnp.asarray(Y0 / self.dr[:, None], dt)
        w = jnp.full(Bn, w0, dt); kk = jnp.zeros(Bn, dt)
        Xa, Ya = X, Y; Xs = jnp.zeros_like(X); Ys = jnp.zeros_like(Y)
        done = np.zeros(Bn, bool); best_X, best_Y = X, Y; it = 0; nrest = np.zeros(Bn, int); it_since = np.zeros(Bn)
        hist = []; done_it = np.full(Bn, -1)
        if method == 'halpern':
            Tx, Ty = X, Y; fpr_r = None; fpr_prev = None
            while it < max_iter:
                X, Y, kk, Tx, Ty, fpr = run_chunk(X, Y, Xa, Ya, kk, w); it += chunk; it_since += chunk
                e, parts, pobj = kkt_j(Tx, Ty); e = np.asarray(e); fpr = np.asarray(fpr)
                newly = (e <= tol) & ~done; done_it[newly] = it
                if newly.any():
                    best_X = jnp.where(jnp.asarray(newly)[None], Tx, best_X); best_Y = jnp.where(jnp.asarray(newly)[None], Ty, best_Y)
                done |= e <= tol
                if fpr_r is None: fpr_r = fpr.copy(); fpr_prev = fpr.copy()
                rest = ((fpr <= beta_suff * fpr_r) | ((fpr <= beta_nec * fpr_r) & (fpr > fpr_prev)) | (it_since >= beta_art * it)) & ~done
                fpr_prev = fpr
                if rest.any():
                    R = jnp.asarray(rest)
                    dx = np.asarray(jnp.linalg.norm(Tx - Xa, axis=0)); dy = np.asarray(jnp.linalg.norm(Ty - Ya, axis=0))
                    wv = np.asarray(w); ok = (dx > 1e-10) & (dy > 1e-10)
                    wn = np.where(ok, np.exp(theta * np.log(np.maximum(dy, 1e-30) / np.maximum(dx, 1e-30)) + (1 - theta) * np.log(wv)), wv)
                    w = jnp.asarray(np.where(rest, wn, wv), dt)
                    X = jnp.where(R[None], Tx, X); Y = jnp.where(R[None], Ty, Y)
                    Xa = jnp.where(R[None], Tx, Xa); Ya = jnp.where(R[None], Ty, Ya)
                    kk = jnp.where(R, 0, kk); fpr_r = np.where(rest, fpr, fpr_r); it_since = np.where(rest, 0, it_since); nrest += rest
                hist.append((it, float(e.max())))
                if verbose and it % (chunk * verbose) == 0:
                    p = np.asarray(parts).max(1)
                    print(f'  it {it:6d}  kkt max {e.max():.2e} (p {p[0]:.1e} d {p[1]:.1e} g {p[2]:.1e})  done {done.sum()}/{Bn}  restarts {nrest.sum()}  w {np.asarray(w).mean():.2e}', flush=True)
                if done.all(): break
            Xc, Yc = Tx, Ty
        else:
            er = None; prev_e = None; Xr, Yr = X, Y
            while it < max_iter:
                X, Y, Xs, Ys, kk = run_chunk(X, Y, Xs, Ys, kk, w); it += chunk; it_since += chunk
                Xav, Yav = Xs / kk[None], Ys / kk[None]
                ec, _, _ = kkt_j(X, Y); ea, _, _ = kkt_j(Xav, Yav); ec = np.asarray(ec); ea = np.asarray(ea)
                ua = jnp.asarray(ea < ec); Xc = jnp.where(ua[None], Xav, X); Yc = jnp.where(ua[None], Yav, Y); e = np.minimum(ea, ec)
                newly = (e <= tol) & ~done; done_it[newly] = it
                if newly.any():
                    best_X = jnp.where(jnp.asarray(newly)[None], Xc, best_X); best_Y = jnp.where(jnp.asarray(newly)[None], Yc, best_Y)
                done |= e <= tol
                if er is None: er = e.copy(); prev_e = e.copy()
                rest = ((e <= beta_suff * er) | ((e <= beta_nec * er) & (e > prev_e)) | (it_since >= beta_art * it)) & ~done
                prev_e = e
                if rest.any():
                    R = jnp.asarray(rest)
                    dx = np.asarray(jnp.linalg.norm(Xc - Xr, axis=0)); dy = np.asarray(jnp.linalg.norm(Yc - Yr, axis=0)); wv = np.asarray(w)
                    ok = (dx > 1e-10) & (dy > 1e-10)
                    wn = np.where(ok, np.exp(theta * np.log(np.maximum(dy, 1e-30) / np.maximum(dx, 1e-30)) + (1 - theta) * np.log(wv)), wv)
                    w = jnp.asarray(np.where(rest, wn, wv), dt)
                    X = jnp.where(R[None], Xc, X); Y = jnp.where(R[None], Yc, Y); Xr = jnp.where(R[None], Xc, Xr); Yr = jnp.where(R[None], Yc, Yr)
                    Xs = jnp.where(R[None], 0, Xs); Ys = jnp.where(R[None], 0, Ys); kk = jnp.where(R, 0, kk)
                    er = np.where(rest, e, er); it_since = np.where(rest, 0, it_since); nrest += rest
                hist.append((it, float(e.max())))
                if verbose and it % (chunk * verbose) == 0:
                    print(f'  it {it:6d}  kkt max {e.max():.2e}  done {done.sum()}/{Bn}  restarts {nrest.sum()}', flush=True)
                if done.all(): break
        Dn = jnp.asarray(done)[None]
        Xf = jnp.where(Dn, best_X, Xc); Yf = jnp.where(Dn, best_Y, Yc)
        e, parts, pobj = kkt_j(Xf, Yf)
        Xo = np.asarray(Xf.astype(jnp.float64) * dc).T; Yo = np.asarray(Yf.astype(jnp.float64) * dr).T
        return Xo, dict(iters=it, done=done, done_it=done_it, kkt=np.asarray(e), parts=np.asarray(parts), obj=np.asarray(pobj), restarts=nrest,
                        wall=time.perf_counter() - t0, hist=hist, Y=Yo)


def from_scipy(c, A_ub, b_ub, A_eq, b_eq, **kw):
    """scipy linprog form (A_ub x <= b_ub) -> BatchLP (G = -A_ub)."""
    G = -sp.csr_matrix(A_ub) if A_ub is not None and A_ub.shape[0] else None
    h = -np.asarray(b_ub) if G is not None else None
    A = sp.csr_matrix(A_eq) if A_eq is not None and A_eq.shape[0] else None
    return BatchLP(c, G, h, A, np.asarray(b_eq) if A is not None else None, **kw)
