"""Batched block IPM, v2: presolve + two-level block elimination (see HANDOFF_lp_gpu.md).

    min c'x  s.t.  G x >= h,  A x = b,  lb[s] <= x <= ub[s]       s = 0..B-1 (shared c, G, h, A, b)

Changes from block_ipm.py (v1):
  1. Presolve (once per matrix): equality rows  v x_p - v x_q = 0  between variables of two different worlds (the SA-1
     symmetry rows Y^(i,j)_(i2,j2) = Y^(i2,j2)_(i,j)) are removed by merging the two copies into ONE global variable.
     As a consequence the consistency rows touch a single world (the slot's free world) and become local.
  2. Equalities are split: LOCAL rows (one world + globals: balance, own copy, consistency) are eliminated inside the world
     block (world KKT [[H_ww, A_l'], [A_l, -delta]]); only LINKING rows (>= 2 worlds: force agreement) and global-only rows
     enter the dense Schur complement.  Cube K12: dense Schur 1804 -> 436 linking rows (+ 916 globals);
     Allegro K12: 4146 -> 1086 (+ 2238 globals).
  3. Per world, only the globals the world touches (compressed list) enter its coupling block.
  4. H = G'DG assembled sparsely (fixed pair lists, one segment_sum), block inverses by Cholesky + GEMMs.
Newton step = Mehrotra predictor-corrector (+ optional Gondzio centrality correctors), same as v1.
"""
import os, time
import numpy as np
import scipy.sparse as sp


def enable_persistent_cache():
    """persistent XLA cache in IPPAS_JAX_CACHE (pace_env.sh); reset JAX's cache state so this works even when other code
    already compiled something in this process (otherwise the cache stays 'disabled/not initialized')."""
    import jax
    d = os.environ.get('IPPAS_JAX_CACHE')
    if not d: return
    if jax.config.jax_compilation_cache_dir != d:
        jax.config.update('jax_compilation_cache_dir', d)
        jax.config.update('jax_persistent_cache_min_compile_time_secs', 1.0)
        try:
            from jax._src import compilation_cache as cc
            cc.reset_cache()
        except Exception:
            pass


def ruiz(K, it=10):
    m, n = K.shape; dr = np.ones(m); dc = np.ones(n); Ks = sp.csr_matrix(K, dtype=np.float64)
    for _ in range(it):
        ra = np.sqrt(np.maximum(abs(Ks).max(1).toarray().ravel(), 1e-12)); ca = np.sqrt(np.maximum(abs(Ks).max(0).toarray().ravel(), 1e-12))
        Ks = sp.diags(1 / ra) @ Ks @ sp.diags(1 / ca); dr /= ra; dc /= ca
    return Ks.tocsr(), dr, dc


def presolve_fixed(G, h, A, b, c, grp, fixed0, lb_t, ub_t):
    """remove variables that are 0 in EVERY LP: fixed0 (template lb = ub = 0) plus implied zeros, propagated through
    inequality rows with h = 0 and a single remaining free variable (e.g. Fn <= f_ref Y with Y = 0 -> Fn <= 0, Fn >= 0;
    then mu Fn -+ Ft >= 0 -> Ft = 0).  lb_t / ub_t = the loosest bounds over all LPs.  Returns reduced data + kept columns."""
    G = sp.csr_matrix(G); n = G.shape[1]; fixed = np.asarray(fixed0, bool).copy()
    lo_ok = np.asarray(lb_t) >= 0; hi_ok = np.asarray(ub_t) <= 0          # x >= 0 known / x <= 0 known
    Gh = G[np.asarray(h) == 0].tocsr(); Gh.eliminate_zeros()
    while True:
        M = Gh.multiply((~fixed).astype(float)[None, :]).tocsr(); M.eliminate_zeros()   # free entries only
        one = np.nonzero(np.diff(M.indptr) == 1)[0]
        if not len(one): break
        j = M.indices[M.indptr[one]]; g = M.data[M.indptr[one]]
        hi_new = np.zeros(n, bool); lo_new = np.zeros(n, bool)
        hi_new[j[g < 0]] = True; lo_new[j[g > 0]] = True
        hi_ok2 = hi_ok | hi_new; lo_ok2 = lo_ok | lo_new; fixed2 = fixed | (hi_ok2 & lo_ok2)
        if (fixed2 == fixed).all() and (hi_ok2 == hi_ok).all() and (lo_ok2 == lo_ok).all(): break
        fixed, hi_ok, lo_ok = fixed2, hi_ok2, lo_ok2
    keep = ~fixed
    G2 = G[:, keep].tocsr(); A2 = sp.csr_matrix(A)[:, keep].tocsr()
    gk = np.diff(G2.indptr) > 0; ak = np.diff(A2.indptr) > 0
    if (np.asarray(h)[~gk] > 1e-12).any() or (np.abs(np.asarray(b)[~ak]) > 1e-12).any(): raise ValueError('presolve_fixed: infeasible empty row')
    return G2[gk], np.asarray(h)[gk], A2[ak], np.asarray(b)[ak], np.asarray(c)[keep], np.asarray(grp)[keep], keep


def presolve_merge(G, A, b, c, grp):
    """merge variable pairs tied by 2-nonzero equality rows (v, -v; rhs 0) across different worlds.
    Returns (G', A', b', c', grp', newcol (n,), members (n', kmax) padded with -1)."""
    A = sp.csr_matrix(A); n = A.shape[1]
    parent = np.arange(n)
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    drop = np.zeros(A.shape[0], bool)
    for r in range(A.shape[0]):
        lo, hi = A.indptr[r], A.indptr[r + 1]
        if hi - lo != 2 or b[r] != 0: continue
        (p, q), (vp, vq) = A.indices[lo:hi], A.data[lo:hi]
        if vp != -vq or grp[p] < 0 or grp[q] < 0 or grp[p] == grp[q]: continue
        rp, rq = find(p), find(q)
        if rp != rq: parent[rq] = rp
        drop[r] = True
    root = np.array([find(i) for i in range(n)])
    uniq, newcol = np.unique(root, return_inverse=True); n2 = len(uniq)
    cnt = np.bincount(newcol, minlength=n2); kmax = cnt.max()
    members = np.full((n2, kmax), -1); fill = np.zeros(n2, int)
    for j in range(n):
        k = newcol[j]; members[k, fill[k]] = j; fill[k] += 1
    grp2 = np.full(n2, -1)
    for k in range(n2):
        ws = set(grp[members[k, :cnt[k]]].tolist())
        grp2[k] = ws.pop() if len(ws) == 1 and -1 not in ws else -1
    T = sp.csr_matrix((np.ones(n), (np.arange(n), newcol)), shape=(n, n2))
    G2 = (sp.csr_matrix(G) @ T).tocsr(); A2 = (A[~drop] @ T).tocsr(); A2.eliminate_zeros(); G2.eliminate_zeros()
    c2 = np.bincount(newcol, weights=c, minlength=n2)
    keep = np.diff(A2.indptr) > 0
    if (np.abs(b[~drop][~keep]) > 0).any(): raise ValueError('presolve produced an inconsistent empty row')
    return G2, A2[keep].tocsr(), b[~drop][keep], c2, grp2, newcol, members


GLOB_LOCAL_MAX = int(os.environ.get('IPM_GLOB_LOCAL_MAX', '8'))


class BlockIPM2:
    def __init__(self, c, G, h, A, b, grp, scale=10, presolve=True, verbose=False, fixed0=None, lb_t=None, ub_t=None):
        import jax
        jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp
        self.jnp = jnp; dt = self.dt = jnp.float64
        t0 = time.perf_counter()
        G = sp.csr_matrix(G); A = sp.csr_matrix(A); h = np.asarray(h, float); b = np.asarray(b, float); c = np.asarray(c, float)
        grp = np.asarray(grp); self.n0 = G.shape[1]; self.keep0 = np.ones(self.n0, bool)
        if fixed0 is not None and np.any(fixed0):
            lb_t = np.zeros(self.n0) if lb_t is None else lb_t; ub_t = np.where(fixed0, 0., np.inf) if ub_t is None else ub_t
            G, h, A, b, c, grp, self.keep0 = presolve_fixed(G, h, A, b, c, grp, fixed0, lb_t, ub_t)
            G = sp.csr_matrix(G); A = sp.csr_matrix(A)
        self.n1 = G.shape[1]
        if presolve:
            G, A, b, c, grp, self.newcol, self.members = presolve_merge(G, A, b, c, grp)
        else:
            self.newcol = np.arange(self.n1); self.members = np.arange(self.n1)[:, None]
        n = G.shape[1]; mG, me = G.shape[0], A.shape[0]
        K = sp.vstack([G, A]).tocsr()
        Ks, dr, dc = ruiz(K, scale) if scale else (K, np.ones(K.shape[0]), np.ones(n))
        self.dr, self.dc = dr, dc
        Gs, As = Ks[:mG].tocsr(), Ks[mG:].tocsr()
        cs = c * dc; hs = h * dr[:mG]; bs = b * dr[mG:]
        self.n, self.mG, self.me = n, mG, me
        W = int(grp.max()) + 1; gidx = np.nonzero(grp < 0)[0]; ng = len(gidx)
        gpos = np.full(n, -1); gpos[gidx] = np.arange(ng)
        widx = [np.nonzero(grp == w)[0] for w in range(W)]; nw = max(len(x) for x in widx)
        Widx = np.full((W, nw), n, int)
        lpos = np.full(n, -1)
        for w, x in enumerate(widx): Widx[w, :len(x)] = x; lpos[x] = np.arange(len(x))

        def row_world(M):
            out = np.full(M.shape[0], -1); multi = np.zeros(M.shape[0], bool); nglob = np.zeros(M.shape[0], int)
            for r in range(M.shape[0]):
                cols = M.indices[M.indptr[r]:M.indptr[r + 1]]; ws = np.unique(grp[cols][grp[cols] >= 0]); nglob[r] = (grp[cols] < 0).sum()
                if len(ws) == 1: out[r] = ws[0]
                elif len(ws) > 1: multi[r] = True
            return out, multi, nglob
        gw, gmulti, _ = row_world(Gs)
        if gmulti.any(): raise ValueError(f'{gmulti.sum()} inequality rows link worlds')
        aw, amulti, aglob = row_world(As)
        aw = np.where(aglob > GLOB_LOCAL_MAX, -1, aw)          # local rows with many globals -> Schur (keeps blocks narrow)
        loc_rows = [np.nonzero(aw == w)[0] for w in range(W)]
        lnk = np.nonzero(aw < 0)[0]
        meL = len(lnk); lnkpos = np.full(me, -1); lnkpos[lnk] = np.arange(meL)
        gl = []
        rows_of = [np.nonzero(gw == w)[0] for w in range(W)]
        for w in range(W):
            cols = np.unique(np.concatenate([Gs.indices[Gs.indptr[r]:Gs.indptr[r + 1]] for r in rows_of[w]] +
                                            [As.indices[As.indptr[r]:As.indptr[r + 1]] for r in loc_rows[w]] + [np.zeros(0, int)]))
            gl.append(np.sort(gpos[cols[grp[cols] < 0]]))
        AsL = As[lnk].tocsr(); AcL = AsL.tocsc(); ew = []
        for w in range(W):
            ew.append(np.unique(np.concatenate([AcL.indices[AcL.indptr[j]:AcL.indptr[j + 1]] for j in widx[w]] + [np.zeros(0, int)])))
        # ---- world groups with separate padding (sorted by coupling width, new group when padding waste > 25%)
        mw_ = np.array([len(gl[w]) + len(ew[w]) for w in range(W)]); order = np.argsort(-mw_, kind='stable'); groups = []; cur = []
        for w in order:
            if cur and mw_[w] < 0.75 * mw_[cur[0]]: groups.append(cur); cur = []
            cur.append(int(w))
        groups.append(cur)
        cat = lambda L, t=int: np.concatenate(L).astype(t) if L else np.zeros(0, t)
        self.groups = []; ginfo = []
        for ws in groups:
            Wg = len(ws); gmax = max(1, max(len(gl[w]) for w in ws)); P = max(1, max(len(ew[w]) for w in ws))
            lmax = max(1, max(len(loc_rows[w]) for w in ws)); M = nw + gmax
            Widx = np.full((Wg, nw), n, int); GL = np.full((Wg, gmax), ng, int); El = np.full((Wg, lmax), me, int); Ew = np.full((Wg, P), meL, int)
            Al = np.zeros((Wg, lmax, nw)); Alg = np.zeros((Wg, lmax, gmax)); Ak = np.zeros((Wg, P, nw))
            pr, pf, pc = [], [], []
            for k, w in enumerate(ws):
                Widx[k, :len(widx[w])] = widx[w]; GL[k, :len(gl[w])] = gl[w]; Ew[k, :len(ew[w])] = ew[w]
                glp = np.full(ng + 1, -1); glp[gl[w]] = np.arange(len(gl[w]))
                for r in rows_of[w]:
                    cols = Gs.indices[Gs.indptr[r]:Gs.indptr[r + 1]]; vals = Gs.data[Gs.indptr[r]:Gs.indptr[r + 1]]
                    li = np.where(grp[cols] >= 0, lpos[cols], nw + glp[np.maximum(gpos[cols], 0)])
                    fl = (k * M + li[:, None]) * M + li[None, :]
                    pr.append(np.full(fl.size, r)); pf.append(fl.ravel()); pc.append((vals[:, None] * vals[None, :]).ravel())
                for q, r in enumerate(loc_rows[w]):
                    El[k, q] = r
                    for j, v in zip(As.indices[As.indptr[r]:As.indptr[r + 1]], As.data[As.indptr[r]:As.indptr[r + 1]]):
                        if grp[j] >= 0: Al[k, q, lpos[j]] += v
                        else: Alg[k, q, glp[gpos[j]]] += v
                if len(ew[w]): sub = AsL[ew[w]][:, widx[w]].toarray(); Ak[k, :sub.shape[0], :sub.shape[1]] = sub
            unit = bool(((Ak != 0).sum(2) <= 1).all())                      # every linking row touches <= 1 var of a world
            Akj = np.where((Ak != 0).any(2), np.abs(Ak).argmax(2), nw); Akv = np.take_along_axis(Ak, np.minimum(Akj, nw - 1)[..., None], 2)[..., 0] * (Akj < nw)
            self.groups.append(dict(Wg=Wg, gmax=gmax, P=P, lmax=lmax, M=M, unit=unit, arrays=dict(Widx=Widx, GL=GL, El=El, Ew=Ew, Al=Al, Alg=Alg, Ak=Ak, Akj=Akj, Akv=Akv,
                                                                                     pr=cat(pr), pf=cat(pf), pc=cat(pc, float))))
            ginfo.append((Wg, gmax, P, lmax, unit))
        prg, pfg, pcg = [], [], []
        for r in np.nonzero(gw < 0)[0]:
            cols = Gs.indices[Gs.indptr[r]:Gs.indptr[r + 1]]; vals = Gs.data[Gs.indptr[r]:Gs.indptr[r + 1]]
            gi = gpos[cols]; fl = gi[:, None] * ng + gi[None, :]
            prg.append(np.full(fl.size, r)); pfg.append(fl.ravel()); pcg.append((vals[:, None] * vals[None, :]).ravel())
        ALg = AsL[:, gidx].toarray()
        self.W, self.nw, self.ng, self.meL = W, nw, ng, meL
        self.info = dict(n0=self.n0, n_fixed_removed=int(self.n0 - self.n1), n=n, W=W, nw=nw, ng=ng, meL=meL, me=me, mG=mG, groups=ginfo)
        J = lambda x: jnp.asarray(x, dt); I = lambda x: jnp.asarray(x, jnp.int32)
        Gco = Gs.tocoo(); Aco = As.tocoo()
        self.d = dict(c=J(cs), h=J(hs), b=J(bs), Gr=I(Gco.row), Gc=I(Gco.col), Gv=J(Gco.data), Ar=I(Aco.row), Ac=I(Aco.col), Av=J(Aco.data),
                      gidx=I(gidx), lnk=I(lnk), prg=I(cat(prg)), pfg=I(cat(pfg)), pcg=J(cat(pcg, float)), ALg=J(ALg),
                      grp=[{k: (I(v) if v.dtype.kind in 'iu' else J(v)) for k, v in g['arrays'].items()} for g in self.groups])
        self.t_setup = time.perf_counter() - t0
        self._solve = None
        if verbose: print('BlockIPM2', self.info, f'setup {self.t_setup:.1f}s', flush=True)

    # ------------------------------------------------------------------------------------------------------------
    def _build(self, max_it, tol, reg_p, reg_d, n_gondzio=0, ret_state=False, legacy=None):
        legacy = ret_state if legacy is None else legacy
        import jax, jax.numpy as jnp
        enable_persistent_cache()
        d = dict(self.d); n, mG, me, nw, ng, meL = self.n, self.mG, self.me, self.nw, self.ng, self.meL
        dt = self.dt; inf = jnp.inf; GS = [(g['Wg'], g['gmax'], g['P'], g['lmax'], g['M']) for g in self.groups]; UN = [g['unit'] for g in self.groups]
        Gx = lambda x: jax.ops.segment_sum(d['Gv'] * x[d['Gc']], d['Gr'], mG)
        GTy = lambda y: jax.ops.segment_sum(d['Gv'] * y[d['Gr']], d['Gc'], n)
        Ax = lambda x: jax.ops.segment_sum(d['Av'] * x[d['Ac']], d['Ar'], me)
        ATy = lambda y: jax.ops.segment_sum(d['Av'] * y[d['Ar']], d['Ac'], n)
        tri = jax.scipy.linalg.solve_triangular
        cho = lambda Lc, B: jax.scipy.linalg.cho_solve((Lc, True), B)
        eye_nw = jnp.eye(nw, dtype=dt)
        pad0 = lambda v: jnp.concatenate([v, jnp.zeros(1, dt)])
        # solver settings: python defaults (debug scripts that call _fns directly) or, in the jitted entry points, traced
        # scalars (prm argument), so ONE executable serves the main and the retry settings
        PR = dict(tol=tol, reg_p=reg_p, reg_d=reg_d, max_it=max_it, ng=n_gondzio)

        BS =int(os.environ.get('IPM_TINV_BS', '64'))

        def tinv(Lm):
            """inverse of a (batched) lower-triangular matrix by recursive 2x2 blocking (GEMMs; small trsm at the leaves)."""
            k = Lm.shape[-1]
            if k <= BS:
                return tri(Lm, jnp.broadcast_to(jnp.eye(k, dtype=dt), Lm.shape), lower=True)
            h = ((k // 2 + 31) // 32) * 32
            Ai = tinv(Lm[..., :h, :h]); Ci = tinv(Lm[..., h:, h:])
            X21 = -(Ci @ (Lm[..., h:, :h] @ Ai))
            top = jnp.concatenate([Ai, jnp.zeros(Ai.shape[:-1] + (k - h,), dt)], -1)
            return jnp.concatenate([top, jnp.concatenate([X21, Ci], -1)], -2)

        CBS = int(os.environ.get('IPM_BCHOL_BS', '256')); CBS_MIN = int(os.environ.get('IPM_BCHOL_MIN', '1500'))

        def chol(A):
            """dense Cholesky; for large matrices right-looking blocked with GEMM updates (library potrf only on the
            diagonal blocks, panel via the GEMM triangular inverse)."""
            k = A.shape[-1]
            if CBS <= 0 or k < CBS_MIN: return jnp.linalg.cholesky(A)
            Lc = jnp.zeros_like(A)
            for b0 in range(0, k, CBS):
                b1 = min(b0 + CBS, k)
                Lkk = jnp.linalg.cholesky(A[..., b0:b1, b0:b1]); Lc = Lc.at[..., b0:b1, b0:b1].set(Lkk)
                if b1 < k:
                    Lik = A[..., b1:, b0:b1] @ jnp.swapaxes(tinv(Lkk), -1, -2)
                    Lc = Lc.at[..., b1:, b0:b1].set(Lik)
                    A = A.at[..., b1:, b1:].add(-(Lik @ jnp.swapaxes(Lik, -1, -2)))
            return Lc

        def factor(DG, Dx, mfree):
            mp = pad0(mfree); Dxp = pad0(Dx); mg = mfree[d['gidx']]; mgp = pad0(mg)
            Hgg = jax.ops.segment_sum(DG[d['prg']] * d['pcg'], d['pfg'], ng * ng).reshape(ng, ng)
            Hgg = jnp.pad(Hgg, ((0, 1), (0, 1))); Cgg = jnp.zeros((ng + 1, ng + 1), dt)
            Qc = jnp.zeros((meL + 1, ng + 1), dt); R = jnp.zeros((meL + 1, meL + 1), dt); fs = []
            for (Wg, gmax, P, lmax, M), unit, a in zip(GS, UN, d['grp']):
                mw = mp[a['Widx']]; mgl = mgp[a['GL']]
                Hl = jax.ops.segment_sum(DG[a['pr']] * a['pc'], a['pf'], Wg * M * M).reshape(Wg, M, M)
                Hww = Hl[:, :nw, :nw] * mw[:, :, None] * mw[:, None, :] + jax.vmap(jnp.diag)(Dxp[a['Widx']] * mw + PR['reg_p'] + (1 - mw))
                Hwg = Hl[:, :nw, nw:] * mw[:, :, None] * mgl[:, None, :]
                Hgg = Hgg.at[a['GL'][:, :, None], a['GL'][:, None, :]].add(Hl[:, nw:, nw:])
                Al = a['Al'] * mw[:, None, :]; Alg = a['Alg'] * mgl[:, None, :]; Ak = a['Ak'] * mw[:, None, :]
                Lw = jnp.linalg.cholesky(Hww)
                Linv = tinv(Lw)
                Hinv = jnp.einsum('wki,wkj->wij', Linv, Linv)
                HiAl = jnp.einsum('wij,wlj->wil', Hinv, Al)
                Sc = jnp.linalg.cholesky(jnp.einsum('wli,wik->wlk', Al, HiAl) + PR['reg_d'] * jnp.eye(lmax, dtype=dt))
                Bt = jnp.concatenate([Hwg, jnp.swapaxes(Ak, 1, 2)], 2)
                Bb = jnp.concatenate([Alg, jnp.zeros((Wg, lmax, P), dt)], 2)
                if unit:     # linking columns are scaled unit vectors: Hinv @ them and their rows of C are gathers
                    akv = a['Akv'] * jnp.take_along_axis(pad0(mfree)[a['Widx']], jnp.minimum(a['Akj'], nw - 1), 1) * (a['Akj'] < nw)
                    Hp = jnp.pad(Hinv, ((0, 0), (0, 0), (0, 1)))
                    Uy = jnp.take_along_axis(Hp, a['Akj'][:, None, :], 2) * akv[:, None, :]
                    U = jnp.concatenate([jnp.einsum('wij,wjm->wim', Hinv, Hwg), Uy], 2)
                else:
                    U = jnp.einsum('wij,wjm->wim', Hinv, Bt)
                Lam = jax.vmap(cho)(Sc, jnp.einsum('wli,wim->wlm', Al, U) - Bb)
                X = U - jnp.einsum('wil,wlm->wim', HiAl, Lam)
                if unit:
                    Xp = jnp.pad(X, ((0, 0), (0, 1), (0, 0)))
                    Cy = jnp.take_along_axis(Xp, a['Akj'][:, :, None], 1) * akv[:, :, None]          # (Wg, P, m) rows of C
                    Cg = jnp.einsum('wig,wik->wgk', Hwg, X) + jnp.einsum('wlg,wlk->wgk', Alg, Lam)   # (Wg, gmax, m)
                    C = jnp.concatenate([Cg, Cy], 1)
                else:
                    C = jnp.einsum('wim,wik->wmk', Bt, X) + jnp.einsum('wlm,wlk->wmk', Bb, Lam)
                Cgg = Cgg.at[a['GL'][:, :, None], a['GL'][:, None, :]].add(C[:, :gmax, :gmax])
                Qc = Qc.at[a['Ew'][:, :, None], a['GL'][:, None, :]].add(C[:, gmax:, :gmax])
                R = R.at[a['Ew'][:, :, None], a['Ew'][:, None, :]].add(C[:, gmax:, gmax:])
                fs.append(dict(Hinv=Hinv, HiAl=HiAl, Sc=Sc, Al=Al, Bt=Bt, Bb=Bb, X=X, Lam=Lam))
            Hgg = Hgg[:ng, :ng] * mg[:, None] * mg[None, :] + jnp.diag(Dx[d['gidx']] * mg + PR['reg_p'] + (1 - mg))
            Pm = Hgg - Cgg[:ng, :ng]
            Q = d['ALg'] * mg[None, :] - Qc[:meL, :ng]
            R = R[:meL, :meL] + PR['reg_d'] * jnp.eye(meL, dtype=dt)
            Pc = chol(Pm); Pci = tinv(Pc)                  # P^-1 = Pci' Pci
            Wq = Pci @ Q.T
            Nc = chol(R + Wq.T @ Wq)
            return dict(g=fs, Pci=Pci, Q=Q, Nc=Nc, mp=mp)

        def ksolve(f, xi, r2):
            mp = f['mp']; xip = pad0(xi) * mp; r2p = pad0(r2)
            rg = xi[d['gidx']] * mp[d['gidx']]; rv = r2[d['lnk']]; keep = []
            for (Wg, gmax, P, lmax, M), a, fg in zip(GS, d['grp'], f['g']):
                xw = xip[a['Widx']]; rl = r2p[a['El']]
                u0 = jnp.einsum('wij,wj->wi', fg['Hinv'], xw)
                l0 = jax.vmap(cho)(fg['Sc'], jnp.einsum('wli,wi->wl', fg['Al'], u0) - rl)
                x0 = u0 - jnp.einsum('wil,wl->wi', fg['HiAl'], l0)
                cz = jnp.einsum('wim,wi->wm', fg['Bt'], x0) + jnp.einsum('wlm,wl->wm', fg['Bb'], l0)
                rg = rg - jnp.zeros(ng + 1, dt).at[a['GL']].add(cz[:, :gmax])[:ng]
                rv = rv - jnp.zeros(meL + 1, dt).at[a['Ew']].add(cz[:, gmax:])[:meL]
                keep.append((x0, l0))
            Pinv = lambda r: f['Pci'].T @ (f['Pci'] @ r)
            v = cho(f['Nc'], f['Q'] @ Pinv(rg) - rv)
            xg = Pinv(rg - f['Q'].T @ v)
            dx = jnp.zeros(n + 1, dt); vv = jnp.zeros(me + 1, dt)
            for (Wg, gmax, P, lmax, M), a, fg, (x0, l0) in zip(GS, d['grp'], f['g'], keep):
                z = jnp.concatenate([pad0(xg)[a['GL']], pad0(v)[a['Ew']]], 1)
                dx = dx.at[a['Widx']].set(x0 - jnp.einsum('wim,wm->wi', fg['X'], z))
                vv = vv.at[a['El']].set(l0 - jnp.einsum('wlm,wm->wl', fg['Lam'], z))
            dx = dx[:n].at[d['gidx']].set(xg); vv = vv[:me].at[d['lnk']].set(v)
            return dx * mp[:n], vv

        cvec = hvec = bvec = None

        def solve_one(dd, lb, ub, st0=None, n_iter=0, final=False, whole=False):
            """st0 None: return the start state. Otherwise run up to n_iter more iterations from st0 (final=True: none) and
            return (state, x, yA, yG, err, pobj, iters)."""
            nonlocal cvec, hvec, bvec
            d.update(dd); cvec, hvec, bvec = d['c'], d['h'], d['b']
            fx = (ub - lb) <= 1e-12; fl = jnp.isfinite(lb) & ~fx; fu = jnp.isfinite(ub) & ~fx
            mfree = (~fx).astype(dt); fl_ = fl.astype(dt); fu_ = fu.astype(dt)
            lbz = jnp.where(fl, lb, 0.); ubz = jnp.where(fu, ub, 0.)
            ncnt = mG + fl_.sum() + fu_.sum()
            def start():
                # Mehrotra least-squares start
                one = jnp.ones(mG, dt); fac0 = factor(one, fl_ + fu_, mfree)
                xf = jnp.where(fx, lb, 0.)
                dx0, _ = ksolve(fac0, GTy(hvec - Gx(xf)) + fl_ * lbz + fu_ * ubz, bvec - Ax(xf)); x = xf + dx0
                w, v = ksolve(fac0, cvec, jnp.zeros(me, dt))
                yA = v; yG = Gx(w); zl = fl_ * w; zu = -fu_ * w
                s = Gx(x) - hvec; sl = jnp.where(fl, x - lbz, 1.); su = jnp.where(fu, ubz - x, 1.)
                pmin = jnp.minimum(s.min(), jnp.minimum(jnp.where(fl, sl, inf).min(), jnp.where(fu, su, inf).min()))
                dmin = jnp.minimum(yG.min(), jnp.minimum(jnp.where(fl, zl, inf).min(), jnp.where(fu, zu, inf).min()))
                dp = jnp.maximum(-1.5 * pmin, 0.) + 1e-2; dd_ = jnp.maximum(-1.5 * dmin, 0.) + 1e-2
                s = s + dp; sl = jnp.where(fl, sl + dp, 1.); su = jnp.where(fu, su + dp, 1.)
                yG = yG + dd_; zl = fl_ * (zl + dd_); zu = fu_ * (zu + dd_)
                sy = s @ yG + (fl_ * sl * zl).sum() + (fu_ * su * zu).sum()
                sumy = yG.sum() + zl.sum() + zu.sum(); sums = s.sum() + (fl_ * sl).sum() + (fu_ * su).sum()
                s = s + 0.5 * sy / sumy; sl = jnp.where(fl, sl + 0.5 * sy / sumy, 1.); su = jnp.where(fu, su + 0.5 * sy / sumy, 1.)
                yG = yG + 0.5 * sy / sums; zl = fl_ * (zl + 0.5 * sy / sums); zu = fu_ * (zu + 0.5 * sy / sums)
                return (x, s, yG, yA, sl, su, zl, zu, jnp.zeros((), jnp.int32), jnp.zeros((), bool))
            nc, nh = jnp.abs(cvec).max() + 1, jnp.maximum(jnp.abs(hvec).max(), jnp.abs(bvec).max()) + 1

            def resid(x, s, yG, yA, sl, su, zl, zu):
                return (hvec - Gx(x) + s, bvec - Ax(x), fl_ * (lbz - x + sl), fu_ * (ubz - x - su),
                        cvec - GTy(yG) - ATy(yA) - zl + zu)

            def errs(x, s, yG, yA, sl, su, zl, zu):
                r1, r2, r3l, r3u, r4 = resid(x, s, yG, yA, sl, su, zl, zu)
                pinf = jnp.maximum(jnp.maximum(jnp.abs(r1).max(), jnp.abs(r2).max()), jnp.maximum(jnp.abs(r3l).max(), jnp.abs(r3u).max())) / nh
                dinf = jnp.abs(r4 * mfree).max() / nc
                pobj = cvec @ x
                dobj = hvec @ yG + bvec @ yA + lbz @ zl - ubz @ zu + (jnp.where(fx, lb, 0.) * r4).sum()
                return jnp.stack([pinf, dinf, jnp.abs(pobj - dobj) / (1 + jnp.abs(pobj) + jnp.abs(dobj))]), pobj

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
                    dx, v = ksolve(fac, xi, r2)
                    ds = Gx(dx) - r1; dyG = (r5 - yG * ds) / s
                    dsl = fl_ * (dx - r3l); dzl = fl_ * (r5l - zl * dsl) / sl
                    dsu = fu_ * (r3u - dx); dzu = fu_ * (r5u - zu * dsu) / su
                    return dx, ds, dyG, -v, dsl, dsu, dzl, dzu

                def steps(a):
                    ap = jnp.minimum(jnp.minimum(step_len(s, a[1]), step_len(jnp.where(fl, sl, 1.), a[4])), step_len(jnp.where(fu, su, 1.), a[5]))
                    ad = jnp.minimum(jnp.minimum(step_len(yG, a[2]), step_len(jnp.where(fl, zl, 1.), a[6])), step_len(jnp.where(fu, zu, 1.), a[7]))
                    return ap, ad

                a = direction(-s * yG, -fl_ * sl * zl, -fu_ * su * zu)
                ap, ad = steps(a)
                mu_aff = ((s + ap * a[1]) @ (yG + ad * a[2]) + (fl_ * (sl + ap * a[4]) * (zl + ad * a[6])).sum()
                          + (fu_ * (su + ap * a[5]) * (zu + ad * a[7])).sum()) / ncnt
                sig = jnp.clip((mu_aff / mu) ** 3, 1e-6, 1.)
                r5 = sig * mu - s * yG - a[1] * a[2]
                r5l = fl_ * (sig * mu - sl * zl - a[4] * a[6]); r5u = fu_ * (sig * mu - su * zu - a[5] * a[7])
                dirn = direction(r5, r5l, r5u)
                # Gondzio multiple centrality correctors (reuse the factorization); a loop (not unrolled) with a traced
                # count: one copy of the solve in the graph, and the count can change without recompiling
                def gondzio(_, carry):
                    dirn, r5, r5l, r5u = carry
                    ap0, ad0 = steps(dirn)
                    apt = jnp.minimum(1., 1.5 * ap0 + 0.1); adt = jnp.minimum(1., 1.5 * ad0 + 0.1)
                    lo, hi = 0.1 * sig * mu, 10. * sig * mu
                    def corr(sv, yv, dsv, dyv, msk):
                        vprod = (sv + apt * dsv) * (yv + adt * dyv)
                        return msk * (jnp.clip(vprod, lo, hi) - vprod)
                    t = corr(s, yG, dirn[1], dirn[2], 1.); tl = corr(sl, zl, dirn[4], dirn[6], fl_); tu = corr(su, zu, dirn[5], dirn[7], fu_)
                    t = jnp.where(t < -hi, -hi, t);
                    cand = direction(r5 + t, r5l + tl, r5u + tu)
                    apc, adc = steps(cand)
                    better = (apc + adc) >= 1.01 * (ap0 + ad0)
                    dirn = tuple(jnp.where(better, cn, dn) for cn, dn in zip(cand, dirn))
                    r5 = jnp.where(better, r5 + t, r5); r5l = jnp.where(better, r5l + tl, r5l); r5u = jnp.where(better, r5u + tu, r5u)
                    return dirn, r5, r5l, r5u
                if isinstance(PR['ng'], int) and PR['ng'] == 0: pass
                else: dirn = jax.lax.fori_loop(0, PR['ng'], gondzio, (dirn, r5, r5l, r5u))[0]
                dx, ds, dyG, dyA, dsl, dsu, dzl, dzu = dirn
                ap, ad = steps(dirn); ap = 0.995 * ap; ad = 0.995 * ad
                old = (x, s, yG, yA, sl, su, zl, zu)
                new = (x + ap * dx, s + ap * ds, yG + ad * dyG, yA + ad * dyA, jnp.where(fl, sl + ap * dsl, 1.),
                       jnp.where(fu, su + ap * dsu, 1.), fl_ * (zl + ad * dzl), fu_ * (zu + ad * dzu))
                e, _ = errs(*new)
                bad = ~jnp.all(jnp.isfinite(e)) | ~jnp.isfinite(ap * ad)
                keep = done | bad
                new = tuple(jnp.where(keep, o, nw_) for o, nw_ in zip(old, new))
                return (*new, it + jnp.where(keep, 0, 1), done | bad | (e.max() <= PR['tol']))

            def run(st, cap):
                return jax.lax.while_loop(lambda st: (~st[-1]) & (st[-2] < cap), body, st)

            if st0 is None:
                if not (legacy or whole): return start()
                st = run(start(), PR['max_it'])
                if ret_state: return st[:8], (fl_, fu_, mfree)
                e, pobj = errs(*st[:8])
                return st[0], st[3], st[2], e, pobj, st[-2]
            st = st0
            if not final:
                st = run(st, jnp.minimum(st0[-2] + n_iter, PR['max_it']))
            e, pobj = errs(*st[:8])
            return st, st[0], st[3], st[2], e, pobj, st[-2]

        def with_prm(f):
            """entry point taking the settings as traced scalars prm = (tol, reg_p, reg_d, max_it, n_gondzio)"""
            def g(prm, *args):
                PR.update(tol=prm[0], reg_p=prm[1], reg_d=prm[2], max_it=prm[3], ng=prm[4])
                try: return f(*args)
                finally: PR.update(tol=tol, reg_p=reg_p, reg_d=reg_d, max_it=max_it, ng=n_gondzio)
            return g

        self._fns = (factor, ksolve, solve_one)
        if legacy: return jax.jit(jax.vmap(solve_one, in_axes=(None, 0, 0)))
        V = lambda f, ax: jax.jit(jax.vmap(with_prm(f), in_axes=(None,) + ax))
        init = V(lambda dd, lb, ub: solve_one(dd, lb, ub), (None, 0, 0))
        step = V(lambda dd, lb, ub, st, k: solve_one(dd, lb, ub, st, k), (None, 0, 0, 0, None))
        fin = V(lambda dd, lb, ub, st: solve_one(dd, lb, ub, st, 0, True), (None, 0, 0, 0))
        full = V(lambda dd, lb, ub: solve_one(dd, lb, ub, whole=True), (None, 0, 0))   # start + iterations + errors, one executable
        return dict(init=init, step=step, fin=fin, full=full)

    def map_bounds(self, LB, UB):
        """original-variable bounds (B, n0) -> presolved (B, n): merged copies take the intersection."""
        LB = LB[:, self.keep0]; UB = UB[:, self.keep0]
        mem = self.members; ok = mem >= 0; idx = np.where(ok, mem, 0)
        lb = np.where(ok[None], LB[:, idx], -np.inf).max(2); ub = np.where(ok[None], UB[:, idx], np.inf).min(2)
        return lb, ub

    # ------------------------------------------------------------------------------------------------------------
    def _graph_sig(self):
        """everything the traced graph depends on besides argument shapes (python-level sizes and flags)."""
        return repr((self.n, self.mG, self.me, self.nw, self.ng, self.meL, str(self.dt),
                     [(g['Wg'], g['gmax'], g['P'], g['lmax'], g['M'], g['unit']) for g in self.groups]))

    def _exe(self, name, args):
        """compiled executable for entry point `name` at these argument shapes: in-process dict, then the on-disk
        executable cache (LP_IPM_EXE_CACHE, shared across nodes; skips tracing AND compiling), else lower + compile
        (+ save).  Settings are traced arguments, so main and retry solves share one executable."""
        import jax
        if not hasattr(self, '_exes'): self._exes = {}
        leaves, tree = jax.tree_util.tree_flatten(args)
        shp = repr((str(tree), [(tuple(getattr(x, 'shape', np.shape(x))), str(getattr(x, 'dtype', type(x))), bool(getattr(x, 'weak_type', False))) for x in leaves]))
        key = _exe_key(name, self._graph_sig(), shp)
        if key in self._exes: return self._exes[key]
        if self._solve is None: self._solve = self._build(80, 1e-5, 1e-8, 1e-6, 0)
        exe = None; d = _exe_dir(); fn = os.path.join(d, f'{name}_{key}.exe') if d else None
        t0 = time.perf_counter()
        if fn and os.path.exists(fn):
            try:
                import pickle
                from jax.experimental import serialize_executable as SE
                with open(fn, 'rb') as f: payload, itree, otree = pickle.load(f)
                exe = SE.deserialize_and_load(payload, itree, otree); src = 'disk'
            except Exception as e:
                print(f'block_ipm2: executable cache unreadable ({e}); recompiling', flush=True); exe = None
        if exe is None:
            enable_persistent_cache()
            exe = self._solve[name].lower(*args).compile(); src = 'compiled'
            if fn:
                try:
                    import pickle
                    from jax.experimental import serialize_executable as SE
                    tmp = fn + f'.{os.getpid()}.tmp'
                    with open(tmp, 'wb') as f: pickle.dump(SE.serialize(exe), f)
                    os.replace(tmp, fn)
                except Exception as e:
                    print(f'block_ipm2: could not save executable ({e})', flush=True)
        if os.environ.get('LP_IPM_VERBOSE'): print(f'  block_ipm2: {name} {src} in {time.perf_counter() - t0:.1f}s', flush=True)
        self._exes[key] = exe
        return exe

    def _prm(self, max_it, tol, reg_p, reg_d, n_gondzio):
        jnp = self.jnp
        return (jnp.asarray(tol, self.dt), jnp.asarray(reg_p, self.dt), jnp.asarray(reg_d, self.dt),
                jnp.asarray(max_it, jnp.int32), jnp.asarray(n_gondzio, jnp.int32))

    def warm(self, nb, chunk=None, buckets=(4, 8, 16, 32, 64, 128, 256)):
        """load or compile the executables solve() will use for a batch of nb LPs, without solving (e.g. in a thread
        while CPU work runs).  Compaction path: init + fin + step at nb (step at the smaller buckets compiles lazily)."""
        import jax
        if chunk is None:
            chunk = int(os.environ.get('IPM_CHUNK', '0'))
        prm = self._prm(80, 1e-4, 1e-8, 1e-6, 2); S = lambda b: jax.ShapeDtypeStruct((b, self.n), self.dt)
        if chunk <= 0: self._exe('full', (prm, self.d, S(nb), S(nb))); return
        a = (prm, self.d, S(nb), S(nb)); self._exe('init', a)
        st = jax.eval_shape(self._solve['init'], *a)
        self._exe('fin', a + (st,))
        kc = jax.ShapeDtypeStruct((), jax.numpy.int32)
        self._exe('step', (prm, self.d, S(nb), S(nb), st, kc))

    def solve(self, LB, UB, max_it=80, tol=1e-5, reg_p=1e-8, reg_d=1e-6, n_gondzio=0, chunk=None, buckets=(4, 8, 16, 32, 64, 128, 256)):
        """batched solve; every `chunk` iterations the unfinished LPs are repacked into the smallest bucket that holds them
        (chunk=0: no compaction, one executable start -> while_loop -> errors for the whole batch)."""
        import jax
        jnp = self.jnp
        if chunk is None:            # compaction (IPM_CHUNK=6) off by default: -9% at best at B >= 32, but every bucket the
            chunk = int(os.environ.get('IPM_CHUNK', '0'))   # batch shrinks through is another compile (init + 4-5 steps)
        prm = self._prm(max_it, tol, reg_p, reg_d, n_gondzio)
        lb, ub = self.map_bounds(np.atleast_2d(LB), np.atleast_2d(UB)); Bn = lb.shape[0]
        t0 = time.perf_counter()
        LBj = jnp.asarray(lb / self.dc[None]); UBj = jnp.asarray(ub / self.dc[None])
        tm = jax.tree_util.tree_map
        if chunk <= 0:
            a = (prm, self.d, LBj, UBj)
            x, yA, yG, e, pobj, its = self._exe('full', a)(*a)
        else:
            a = (prm, self.d, LBj, UBj); st = self._exe('init', a)(*a)
            lane_iters = 0; kc = jnp.asarray(chunk, jnp.int32)
            while True:
                done = np.asarray(st[-1]) | (np.asarray(st[-2]) >= max_it)
                act = np.nonzero(~done)[0]
                if len(act) == 0: break
                nb = next((b for b in buckets if b >= len(act)), len(act))
                idx = np.r_[act, np.repeat(act[-1:], nb - len(act))]
                ij = jnp.asarray(idx)
                a = (prm, self.d, LBj[ij], UBj[ij], tm(lambda v: v[ij], st), kc)
                sub = self._exe('step', a)(*a)[0]
                aj = jnp.asarray(act); k = len(act)
                st = tm(lambda full, part: full.at[aj].set(part[:k]), st, sub)
                lane_iters += nb * chunk
            self.last_lane_iters = lane_iters
            a = (prm, self.d, LBj, UBj, st)
            st, x, yA, yG, e, pobj, its = self._exe('fin', a)(*a)
        x = np.asarray(x) * self.dc[None]
        wall = time.perf_counter() - t0
        xf = np.zeros((x.shape[0], self.n0)); xf[:, self.keep0] = x[:, self.newcol]
        return xf, dict(err=np.asarray(e), obj=np.asarray(pobj), iters=np.asarray(its), wall=wall)


_SRC_HASH = None


def _exe_key(name, sig, shp):
    """executable cache key: this file's source, jax/jaxlib versions, device kind, graph-shaping env and XLA flags."""
    global _SRC_HASH
    import hashlib, jax, jaxlib
    if _SRC_HASH is None:
        _SRC_HASH = hashlib.sha1(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
    env = [(k, os.environ.get(k, '')) for k in ('IPM_TINV_BS', 'IPM_BCHOL_BS', 'IPM_BCHOL_MIN', 'XLA_FLAGS')]
    dev = jax.devices()[0]
    parts = [name, _SRC_HASH, jax.__version__, jaxlib.__version__, dev.platform, getattr(dev, 'device_kind', ''), repr(env), sig, shp]
    return hashlib.sha1('|'.join(parts).encode()).hexdigest()[:24]


def _exe_dir():
    """shared (cross-node) cache of compiled solver executables; a few files per task x batch size. '' disables."""
    d = os.environ.get('LP_IPM_EXE_CACHE', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'lp_ipm_exe'))
    if d: os.makedirs(d, exist_ok=True)
    return d


def from_scipy(c, A_ub, b_ub, A_eq, b_eq, grp, **kw):
    return BlockIPM2(c, -sp.csr_matrix(A_ub), -np.asarray(b_ub), sp.csr_matrix(A_eq), np.asarray(b_eq), grp, **kw)


def _np_tree(t):
    import jax
    return jax.tree_util.tree_map(np.asarray, t)


def _getstate(self):
    st = {k: v for k, v in self.__dict__.items() if k not in ('jnp', 'dt', '_solve', '_fns', '_exes')}
    st['d'] = _np_tree(self.d); return st


def _setstate(self, st):
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    self.__dict__.update(st); self.jnp = jnp; self.dt = jnp.float64; self._solve = None
    self.d = jax.tree_util.tree_map(jnp.asarray, st['d'])


BlockIPM2.__getstate__ = _getstate
BlockIPM2.__setstate__ = _setstate
