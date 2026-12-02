"""Batched block-structured interior-point LP solver (JAX, GPU) for the SA-1 stage LPs.

    min c'x  s.t.  G x >= h,  A x = b,  lb[s] <= x <= ub[s]           s = 0..B-1 (shared c, G, h, A, b)

Structure (SA-1 wrench LP, verified on CubeLift K12: 52 worlds x 255 vars + 52 global activity vars):
  * columns: world blocks w = 0..W-1 (conditional copies Y, Fn, Ft, Sn, St, slack of one world) + globals g (activities a)
  * EVERY inequality row touches one world (+ globals) or globals only     -> H = G'DG + bound terms is block-arrowhead
  * equality rows may link worlds (consistency / symmetry)                  -> handled in a dense Schur complement
Newton step (Mehrotra predictor-corrector, one factorization per iteration, two solves):
  [H  A'; A  -delta I] [dx; v] = [xi; r2]
  1. batched Cholesky of the W world blocks H_ww (W x nw x nw)
  2. F_w = L_w^{-1} [H_wg | A_w'] with A_w compressed to the equality rows world w touches (P per world)
  3. Schur on (globals, equality multipliers): P = H_gg - sum F_g'F_g (ng x ng), Q = A_g - sum F_y'F_g, R = delta + sum F_y'F_y
     N = R + Q P^{-1} Q' (me x me) dense Cholesky
Everything is vmapped over the batch of LPs (stages x seeds), which share the matrices and differ only in bounds.
Ruiz scaling (diagonal, so the block structure is kept). dtype float32 or float64.
"""
import os, time
import numpy as np
import scipy.sparse as sp


def ruiz(K, it=10):
    m, n = K.shape; dr = np.ones(m); dc = np.ones(n); Ks = sp.csr_matrix(K, dtype=np.float64)
    for _ in range(it):
        ra = np.sqrt(np.maximum(abs(Ks).max(1).toarray().ravel(), 1e-12)); ca = np.sqrt(np.maximum(abs(Ks).max(0).toarray().ravel(), 1e-12))
        Ks = sp.diags(1 / ra) @ Ks @ sp.diags(1 / ca); dr /= ra; dc /= ca
    return Ks.tocsr(), dr, dc


class BlockIPM:
    def __init__(self, c, G, h, A, b, grp, dtype='float64', scale=10):
        """grp[j] = world index of column j, or -1 for a global column. G, A scipy sparse (G x >= h, A x = b)."""
        import jax
        jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp
        self.jnp = jnp; self.mixed = dtype == 'mixed'
        self.dt = jnp.float32 if dtype == 'float32' else jnp.float64          # iterates / residuals
        self.dtl = jnp.float32 if dtype in ('float32', 'mixed') else jnp.float64   # factorization (mixed: fp32 + fp64 refinement)
        t0 = time.perf_counter()
        G = sp.csr_matrix(G); A = sp.csr_matrix(A); n = G.shape[1]; mG, me = G.shape[0], A.shape[0]
        K = sp.vstack([G, A]).tocsr()
        Ks, dr, dc = ruiz(K, scale) if scale else (K, np.ones(K.shape[0]), np.ones(n))
        self.dr, self.dc = dr, dc
        Gs, As = Ks[:mG].tocsr(), Ks[mG:].tocsr(); cs = np.asarray(c, float) * dc; hs = np.asarray(h, float) * dr[:mG]; bs = np.asarray(b, float) * dr[mG:]
        self.n, self.mG, self.me = n, mG, me
        grp = np.asarray(grp); W = int(grp.max()) + 1; gidx = np.nonzero(grp < 0)[0]; ng = len(gidx)
        widx = [np.nonzero(grp == w)[0] for w in range(W)]; nw = max(len(x) for x in widx)
        Widx = np.full((W, nw), n, int)                                   # padding -> dummy column n
        for w, x in enumerate(widx): Widx[w, :len(x)] = x
        # local position of each column: world vars -> (w, k), globals -> ng position
        gpos = np.full(n + 1, -1); gpos[gidx] = np.arange(ng)
        # ---- inequality rows by world
        rw = np.full(mG, -1)
        for r in range(mG):
            cols = Gs.indices[Gs.indptr[r]:Gs.indptr[r + 1]]; ws = set(grp[cols][grp[cols] >= 0].tolist())
            if len(ws) > 1: raise ValueError(f'inequality row {r} links worlds {ws}')
            rw[r] = ws.pop() if ws else -1
        rows_w = [np.nonzero(rw == w)[0] for w in range(W)]; rmax = max(len(x) for x in rows_w); rows_g = np.nonzero(rw < 0)[0]
        Rw = np.full((W, rmax), mG, int)
        for w, x in enumerate(rows_w): Rw[w, :len(x)] = x
        # dense per-world G blocks over [world vars | globals]
        Gw = np.zeros((W, rmax, nw + ng)); colpos = {}
        for w in range(W):
            lp = {j: k for k, j in enumerate(widx[w])}
            sub = Gs[rows_w[w]].tocoo()
            for r_, j, v in zip(sub.row, sub.col, sub.data):
                Gw[w, r_, lp[j] if j in lp else nw + gpos[j]] += v
        Gg = Gs[rows_g][:, gidx].toarray()
        # ---- equality rows touched by each world (compressed), global part dense
        Ac = As.tocsc(); eq_w = []
        for w in range(W):
            rr = np.unique(np.concatenate([Ac.indices[Ac.indptr[j]:Ac.indptr[j + 1]] for j in widx[w]]))
            eq_w.append(rr)
        P = max(len(x) for x in eq_w)
        Ew = np.full((W, P), me, int); Aw = np.zeros((W, P, nw))
        for w in range(W):
            Ew[w, :len(eq_w[w])] = eq_w[w]
            sub = As[eq_w[w]][:, widx[w]].toarray(); Aw[w, :sub.shape[0], :sub.shape[1]] = sub
        Ag = As[:, gidx].toarray()
        self.W, self.nw, self.ng, self.P, self.rmax = W, nw, ng, P, rmax
        self.info = dict(W=W, nw=nw, ng=ng, P=P, rmax=rmax, rows_glob=len(rows_g), me=me, mG=mG, n=n)
        dt = self.dt; J = lambda x: jnp.asarray(x, dt); I = lambda x: jnp.asarray(x, jnp.int32)
        Gc = Gs.tocoo(); Acoo = As.tocoo()
        self.d = dict(c=J(cs), h=J(hs), b=J(bs), Gr=I(Gc.row), Gc=I(Gc.col), Gv=J(Gc.data), Ar=I(Acoo.row), Ac=I(Acoo.col), Av=J(Acoo.data),
                      Widx=I(Widx), gidx=I(gidx), Rw=I(Rw), rows_g=I(rows_g), Ew=I(Ew))
        Jl = lambda x: jnp.asarray(x, self.dtl)
        self.d.update(Gw=Jl(Gw), Gg=Jl(Gg), Aw=Jl(Aw), Ag=Jl(Ag))
        self.t_setup = time.perf_counter() - t0
        self._solve = None

    # ------------------------------------------------------------------------------------------------------------
    def _build(self, max_it, tol, reg_p, reg_d, trace=False, start='mehrotra', ret_state=False):
        import jax, jax.numpy as jnp
        d = dict(self.d); n, mG, me, W, nw, ng, P = self.n, self.mG, self.me, self.W, self.nw, self.ng, self.P; dt = self.dt
        Gx = lambda x: jax.ops.segment_sum(d['Gv'] * x[d['Gc']], d['Gr'], mG)
        GTy = lambda y: jax.ops.segment_sum(d['Gv'] * y[d['Gr']], d['Gc'], n)
        Ax = lambda x: jax.ops.segment_sum(d['Av'] * x[d['Ac']], d['Ar'], me)
        ATy = lambda y: jax.ops.segment_sum(d['Av'] * y[d['Ar']], d['Ac'], n)
        tri = jax.scipy.linalg.solve_triangular
        cvec, hvec, bvec = d['c'], d['h'], d['b']
        inf = jnp.inf

        dl = self.dtl; nref = int(os.environ.get('IPM_NREF', '4')) if self.mixed else 0
        erel = float(os.environ.get('IPM_EREL', '1e-5')) if dl == jnp.float32 else 0.     # relative diagonal boost of the fp32 factors
        bump = lambda M: M + erel * jnp.diag(jnp.diag(M)) if erel else M
        reg_pl = max(reg_p, 1e-6) if dl == jnp.float32 else reg_p; reg_dl = max(reg_d, 1e-5) if dl == jnp.float32 else reg_d

        def factor(DG, Dx, mfree):
            """DG (mG,) row weights, Dx (n,) bound weights, mfree (n,) 1 = free to move. Returns factor tuple."""
            DG = DG.astype(dl); Dx = Dx.astype(dl); mfree = mfree.astype(dl); dt = dl; reg_p, reg_d = reg_pl, reg_dl
            DGp = jnp.concatenate([DG, jnp.zeros(1, dt)]); Dxp = jnp.concatenate([Dx, jnp.zeros(1, dt)])
            mp = jnp.concatenate([mfree, jnp.zeros(1, dt)])
            dw = DGp[d['Rw']]                                                   # (W, rmax)
            Hfull = jnp.einsum('wrk,wr,wrl->wkl', d['Gw'], dw, d['Gw'])        # (W, nw+ng, nw+ng)
            mw = mp[d['Widx']]; mg = mfree[d['gidx']]
            Hww = Hfull[:, :nw, :nw] * mw[:, :, None] * mw[:, None, :]
            Hww = Hww + jax.vmap(jnp.diag)(Dxp[d['Widx']] * mw + reg_p + (1 - mw))
            Hwg = Hfull[:, :nw, nw:] * mw[:, :, None] * mg[None, None, :]
            Hgg = Hfull[:, nw:, nw:].sum(0) + (d['Gg'].T * DG[d['rows_g']]) @ d['Gg']
            Hgg = Hgg * mg[:, None] * mg[None, :] + jnp.diag(Dx[d['gidx']] * mg + reg_p + (1 - mg))
            Awm = d['Aw'] * mw[:, None, :]; Agm = d['Ag'] * mg[None, :]
            Lw = jnp.linalg.cholesky(jax.vmap(bump)(Hww) if erel else Hww)
            K = jnp.concatenate([Hwg, jnp.swapaxes(Awm, 1, 2)], 2)             # (W, nw, ng+P)
            F = tri(Lw, K, lower=True)
            C = jnp.einsum('wki,wkj->wij', F, F)                                 # (W, ng+P, ng+P)
            Pm = Hgg - C[:, :ng, :ng].sum(0)
            Q = jnp.zeros((me + 1, ng), dt).at[d['Ew']].add(-jnp.swapaxes(C[:, :ng, ng:], 1, 2))[:me] + Agm
            R = jnp.zeros((me + 1, me + 1), dt).at[d['Ew'][:, :, None], d['Ew'][:, None, :]].add(C[:, ng:, ng:])[:me, :me]
            R = R + reg_d * jnp.eye(me, dtype=dt)
            # fp32: P = Hgg - sum F'F cancels (entries ~1e5 -> ~1); regularize relative to the PRE-cancellation diagonal
            Pc = jnp.linalg.cholesky(Pm + erel * jnp.diag(jnp.diag(Hgg)) if erel else Pm)
            PiQT = jax.scipy.linalg.cho_solve((Pc, True), Q.T)
            Nm = R + Q @ PiQT
            Nc = jnp.linalg.cholesky(bump(Nm) + (erel * jnp.max(jnp.diag(Nm)) * 1e-2) * jnp.eye(me, dtype=dt) if erel else Nm)
            return Lw, F, Pc, Q, Nc, mp

        def ksolve(fac, xi, r2):
            Lw, F, Pc, Q, Nc, mp = fac
            dt = dl; out_dt = xi.dtype; xi = xi.astype(dl); r2 = r2.astype(dl)
            xip = jnp.concatenate([xi, jnp.zeros(1, dt)]) * mp
            t = tri(Lw, xip[d['Widx']][..., None], lower=True)[..., 0]          # (W, nw)
            Ft = jnp.einsum('wki,wk->wi', F, t)
            rg = xi[d['gidx']] * mp[d['gidx']] - Ft[:, :ng].sum(0)
            rv = r2 - jnp.zeros(me + 1, dt).at[d['Ew']].add(Ft[:, ng:])[:me]
            Pr = jax.scipy.linalg.cho_solve((Pc, True), rg)
            v = jax.scipy.linalg.cho_solve((Nc, True), Q @ Pr - rv)
            xg = jax.scipy.linalg.cho_solve((Pc, True), rg - Q.T @ v)
            vp = jnp.concatenate([v, jnp.zeros(1, dt)])
            z = jnp.concatenate([jnp.broadcast_to(xg, (W, ng)), vp[d['Ew']]], 1)
            xw = tri(Lw, (t - jnp.einsum('wki,wi->wk', F, z))[..., None], lower=True, trans=1)[..., 0]
            dx = jnp.zeros(n + 1, dt).at[d['Widx']].set(xw)[:n].at[d['gidx']].set(xg)
            return (dx * mp[:n]).astype(out_dt), v.astype(out_dt)

        def lin(fac, DG, Dx, mfree, xi, r2):
            """KKT solve with the (possibly fp32) factor + iterative refinement against the fp64 operator."""
            dx, v = ksolve(fac, xi, r2)
            def Kop(dx, v):
                mdx = mfree * dx
                top = mfree * GTy(DG * Gx(mdx)) + (Dx * mfree + reg_p) * mdx + (1 - mfree) * dx + mfree * ATy(v)
                return top, Ax(mdx) - reg_d * v
            for _ in range(nref):
                t1, t2 = Kop(dx, v); ddx, dv = ksolve(fac, xi * mfree - t1, r2 - t2); dx = dx + ddx; v = v + dv
            return dx, v

        def solve_one(dd, lb, ub):
            nonlocal cvec, hvec, bvec
            d.update(dd); cvec, hvec, bvec = d['c'], d['h'], d['b']      # data as traced arguments (no constant folding)
            fx = (ub - lb) <= 1e-12; fl = jnp.isfinite(lb) & ~fx; fu = jnp.isfinite(ub) & ~fx
            mfree = (~fx).astype(dt); fl_ = fl.astype(dt); fu_ = fu.astype(dt)
            lbz = jnp.where(fl, lb, 0.); ubz = jnp.where(fu, ub, 0.)
            x = jnp.where(fx, lb, jnp.where(fl & fu, 0.5 * (lb + ub), jnp.where(fl, lbz + 1, jnp.where(fu, ubz - 1, 0.))))
            s = jnp.maximum(Gx(x) - hvec, 1.); yG = jnp.ones(mG, dt); yA = jnp.zeros(me, dt)
            sl = jnp.where(fl, x - lbz, 1.); su = jnp.where(fu, ubz - x, 1.); zl = fl_ * 1.; zu = fu_ * 1.
            ncnt = mG + fl_.sum() + fu_.sum()
            if start == 'mehrotra':
                # least-squares primal / dual start (one factorization with unit weights), then Mehrotra shifts
                fac0 = factor(jnp.ones(mG, dt), fl_ + fu_, mfree)
                ks0 = lambda xi, r2: lin(fac0, jnp.ones(mG, dt), fl_ + fu_, mfree, xi, r2)
                xf = jnp.where(fx, lb, 0.)
                xi0 = GTy(hvec - Gx(xf)) + fl_ * lbz + fu_ * ubz
                dx0, _ = ks0(xi0, bvec - Ax(xf)); x = xf + dx0
                w, v = ks0(cvec, jnp.zeros(me, dt))
                yA = v; yG = Gx(w); zl = fl_ * w; zu = -fu_ * w
                s = Gx(x) - hvec; sl = jnp.where(fl, x - lbz, 1.); su = jnp.where(fu, ubz - x, 1.)
                pmin = jnp.minimum(s.min(), jnp.minimum(jnp.where(fl, sl, inf).min(), jnp.where(fu, su, inf).min()))
                dmin = jnp.minimum(yG.min(), jnp.minimum(jnp.where(fl, zl, inf).min(), jnp.where(fu, zu, inf).min()))
                dp = jnp.maximum(-1.5 * pmin, 0.) + 1e-2; dd = jnp.maximum(-1.5 * dmin, 0.) + 1e-2
                s = s + dp; sl = jnp.where(fl, sl + dp, 1.); su = jnp.where(fu, su + dp, 1.)
                yG = yG + dd; zl = fl_ * (zl + dd); zu = fu_ * (zu + dd)
                sy = s @ yG + (fl_ * sl * zl).sum() + (fu_ * su * zu).sum()
                sumy = yG.sum() + zl.sum() + zu.sum(); sums = s.sum() + (fl_ * sl).sum() + (fu_ * su).sum()
                s = s + 0.5 * sy / sumy; sl = jnp.where(fl, sl + 0.5 * sy / sumy, 1.); su = jnp.where(fu, su + 0.5 * sy / sumy, 1.)
                yG = yG + 0.5 * sy / sums; zl = fl_ * (zl + 0.5 * sy / sums); zu = fu_ * (zu + 0.5 * sy / sums)
            nc, nh = jnp.abs(cvec).max() + 1, jnp.maximum(jnp.abs(hvec).max(), jnp.abs(bvec).max()) + 1

            def resid(x, s, yG, yA, sl, su, zl, zu):
                r1 = hvec - Gx(x) + s; r2 = bvec - Ax(x)
                r3l = fl_ * (lbz - x + sl); r3u = fu_ * (ubz - x - su)
                r4 = cvec - GTy(yG) - ATy(yA) - zl + zu
                return r1, r2, r3l, r3u, r4

            def errs(x, s, yG, yA, sl, su, zl, zu):
                r1, r2, r3l, r3u, r4 = resid(x, s, yG, yA, sl, su, zl, zu)
                pinf = jnp.maximum(jnp.maximum(jnp.abs(r1).max(), jnp.abs(r2).max()), jnp.maximum(jnp.abs(r3l).max(), jnp.abs(r3u).max())) / nh
                dinf = jnp.abs(r4 * mfree).max() / nc
                pobj = cvec @ x
                dobj = hvec @ yG + bvec @ yA + lbz @ zl - ubz @ zu + (jnp.where(fx, lb, 0.) * r4).sum()
                gap = jnp.abs(pobj - dobj) / (1 + jnp.abs(pobj) + jnp.abs(dobj))
                return jnp.stack([pinf, dinf, gap]), pobj

            def step_len(v, dv):
                return jnp.minimum(1., jnp.min(jnp.where(dv < 0, -v / jnp.where(dv < 0, dv, -1.), inf)))

            def body(st):
                x, s, yG, yA, sl, su, zl, zu, it, done = st
                r1, r2, r3l, r3u, r4 = resid(x, s, yG, yA, sl, su, zl, zu)
                mu = (s @ yG + (fl_ * sl * zl).sum() + (fu_ * su * zu).sum()) / ncnt
                DG = yG / s; Dl = fl_ * zl / sl; Du = fu_ * zu / su
                fac = factor(DG, Dl + Du, mfree)

                def direction(r5, r5l, r5u):
                    xi = -r4 + GTy(DG * r1 + r5 / s) + Dl * r3l + fl_ * r5l / sl + Du * r3u - fu_ * r5u / su
                    dx, v = lin(fac, DG, Dl + Du, mfree, xi, r2)
                    dyA = -v
                    ds = Gx(dx) - r1; dyG = (r5 - yG * ds) / s
                    dsl = fl_ * (dx - r3l); dzl = fl_ * (r5l - zl * dsl) / sl
                    dsu = fu_ * (r3u - dx); dzu = fu_ * (r5u - zu * dsu) / su
                    return dx, ds, dyG, dyA, dsl, dsu, dzl, dzu

                # predictor
                a = direction(-s * yG, -fl_ * sl * zl, -fu_ * su * zu)
                ap = jnp.minimum(jnp.minimum(step_len(s, a[1]), step_len(jnp.where(fl, sl, 1.), a[4])), step_len(jnp.where(fu, su, 1.), a[5]))
                ad = jnp.minimum(jnp.minimum(step_len(yG, a[2]), step_len(jnp.where(fl, zl, 1.), a[6])), step_len(jnp.where(fu, zu, 1.), a[7]))
                mu_aff = ((s + ap * a[1]) @ (yG + ad * a[2]) + (fl_ * (sl + ap * a[4]) * (zl + ad * a[6])).sum()
                          + (fu_ * (su + ap * a[5]) * (zu + ad * a[7])).sum()) / ncnt
                sig = jnp.clip((mu_aff / mu) ** 3, 1e-6, 1.)
                # corrector
                r5 = sig * mu - s * yG - a[1] * a[2]
                r5l = fl_ * (sig * mu - sl * zl - a[4] * a[6]); r5u = fu_ * (sig * mu - su * zu - a[5] * a[7])
                dx, ds, dyG, dyA, dsl, dsu, dzl, dzu = direction(r5, r5l, r5u)
                ap = 0.995 * jnp.minimum(jnp.minimum(step_len(s, ds), step_len(jnp.where(fl, sl, 1.), dsl)), step_len(jnp.where(fu, su, 1.), dsu))
                ad = 0.995 * jnp.minimum(jnp.minimum(step_len(yG, dyG), step_len(jnp.where(fl, zl, 1.), dzl)), step_len(jnp.where(fu, zu, 1.), dzu))
                ap = jnp.minimum(ap, 1.); ad = jnp.minimum(ad, 1.)
                old = (x, s, yG, yA, sl, su, zl, zu)
                x = x + ap * dx; s = s + ap * ds; sl = jnp.where(fl, sl + ap * dsl, 1.); su = jnp.where(fu, su + ap * dsu, 1.)
                yG = yG + ad * dyG; yA = yA + ad * dyA; zl = fl_ * (zl + ad * dzl); zu = fu_ * (zu + ad * dzu)
                new = (x, s, yG, yA, sl, su, zl, zu)
                e, _ = errs(*new)
                bad = ~jnp.all(jnp.isfinite(e)) | ~jnp.isfinite(ap * ad)          # breakdown: keep the last iterate, stop
                keep = done | bad
                new = tuple(jnp.where(keep, o, nw_) for o, nw_ in zip(old, new))
                it = it + jnp.where(keep, 0, 1)
                done = done | bad | (e.max() <= tol)
                return (*new, it, done)

            st = (x, s, yG, yA, sl, su, zl, zu, jnp.zeros((), jnp.int32), jnp.zeros((), bool))
            if trace:
                def scan_f(st, _):
                    st = body(st); e, pobj = errs(*st[:8])
                    mu = (st[1] @ st[2] + (fl_ * st[4] * st[6]).sum() + (fu_ * st[5] * st[7]).sum()) / ncnt
                    return st, jnp.concatenate([e, jnp.stack([pobj, mu, jnp.abs(st[0]).max(), jnp.abs(st[3]).max(), jnp.abs(st[2]).max(), st[1].min()])])
                return jax.lax.scan(scan_f, st, None, length=max_it)[1]
            st = jax.lax.while_loop(lambda st: (~st[-1]) & (st[-2] < max_it), body, st)
            if ret_state: return st[:8], (fl_, fu_, mfree)
            e, pobj = errs(*st[:8])
            return st[0], st[3], st[2], e, pobj, st[-2]

        self._fns = (factor, ksolve, solve_one)
        return jax.jit(jax.vmap(solve_one, in_axes=(None, 0, 0)))

    def trace(self, lb, ub, max_it=20, reg_p=1e-9, reg_d=1e-9):
        import jax
        f = jax.jit(self._build(max_it, 0., reg_p, reg_d, trace=True).__wrapped__ if False else None) if False else None
        self._build(max_it, 0., reg_p, reg_d, trace=True, start=os.environ.get('IPM_START', 'mehrotra'))
        so = self._fns[2]
        return np.asarray(jax.jit(so)(self.d, self.jnp.asarray(lb / self.dc, self.dt), self.jnp.asarray(ub / self.dc, self.dt)))

    def solve(self, LB, UB, max_it=80, tol=1e-6, reg_p=None, reg_d=None):
        jnp = self.jnp
        f32 = self.dt == jnp.float32
        reg_p = reg_p if reg_p is not None else (1e-6 if f32 else 1e-9); reg_d = reg_d if reg_d is not None else (1e-6 if f32 else 1e-9)
        key = (max_it, tol, reg_p, reg_d)
        if self._solve is None or self._solve[0] != key: self._solve = (key, self._build(max_it, tol, reg_p, reg_d))
        LB = np.atleast_2d(LB); UB = np.atleast_2d(UB)
        t0 = time.perf_counter()
        x, yA, yG, e, pobj, its = self._solve[1](self.d, jnp.asarray(LB / self.dc[None], self.dt), jnp.asarray(UB / self.dc[None], self.dt))
        x = np.asarray(x, np.float64) * self.dc[None]
        wall = time.perf_counter() - t0
        return x, dict(err=np.asarray(e), obj=np.asarray(pobj, np.float64), iters=np.asarray(its), wall=wall)


def from_scipy(c, A_ub, b_ub, A_eq, b_eq, grp, **kw):
    return BlockIPM(c, -sp.csr_matrix(A_ub), -np.asarray(b_ub), sp.csr_matrix(A_eq), np.asarray(b_eq), grp, **kw)
