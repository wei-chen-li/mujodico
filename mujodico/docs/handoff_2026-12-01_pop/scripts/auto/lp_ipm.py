"""Drop-in replacement for lp.solve_decomposed(B): batched block IPM on the GPU (block_ipm2.py; v1 = block_ipm.py).

    import lp_ipm
    r  = lp_ipm.solve_decomposed_ipm(B)          # one seed; same keys as lp.solve_decomposed: status, wall, a, fn, slack
    rs = lp_ipm.solve_many([B1, B2, ...])        # all seeds of a task in ONE batched solve (list of the same dicts)

Structure exploited (HANDOFF_lp_gpu.md):
  * the stage LPs of all steps AND all seeds of a task share matrix / cost / rhs; only bounds differ (reach, rest).
    -> the stage LP is built once per task (STRUCTURE cache, keyed by the builder inputs; in-process + disk) and each
       stage's bounds are derived from the variable map (stage_bounds, verified equal to the builder: check_bounds);
  * identical bound patterns (within a seed and across seeds) are solved once (SOLUTION cache, in-process + disk);
  * all distinct LPs of a call go into one batched GPU solve, padded to a few batch sizes (one compile per size,
    persisted in IPPAS_JAX_CACHE).
Env: LP_IPM_VER (2), LP_IPM_TOL (1e-4), LP_IPM_GONDZIO (2), LP_IPM_CACHE (/tmp/$USER/lp_ipm_cache; '' disables disk cache),
     LP_IPM_EXE_CACHE (compiled solver executables, shared across nodes; default ../../results/lp_ipm_exe; '' disables),
     LP_IPM_VERBOSE=1 (report executable load / compile times).
"""
import os, sys, time, hashlib, pickle
import numpy as np
import scipy.sparse as sp

BUCKETS = (4, 8, 16, 32, 64, 128, 256)
RETRY_ERR = 1e-3                                                            # re-solve LPs whose final KKT error exceeds this
RETRY_SETTINGS = dict(tol=1e-5, n_gondzio=0, reg_p=1e-7, reg_d=1e-5, max_it=120)
_STRUCT = {}            # struct key -> dict(solver, maps, lb0, ub0)
_SOL = {}               # (struct key, bounds hash) -> dict(a, fn, slack, obj, err, iters)


def _cache_dir():
    d = os.environ.get('LP_IPM_CACHE', f"/tmp/{os.environ.get('USER', 'u')}/lp_ipm_cache")
    if d: os.makedirs(d, exist_ok=True)
    return d


def _jax_cache():
    import block_ipm2
    block_ipm2.enable_persistent_cache()


def _h(*arrs):
    m = hashlib.sha1()
    for a in arrs: m.update(np.ascontiguousarray(np.round(np.asarray(a, dtype=np.float64), 9) + 0.).tobytes()); m.update(b'|')
    return m.hexdigest()[:20]


def struct_key(B):
    """hash of everything the stage-LP matrix / cost / rhs depends on (not reach / rest, which only set bounds)."""
    parts = [len(B['slots']), B['mu'], B['mg'], B['grav']]
    for p in B['patches']: parts += [p['c'], p['n'], p['T']]
    parts.append(np.array(B['excl'], float).ravel() if len(B['excl']) else np.zeros(0))
    sup = B.get('support')
    if sup is not None: parts += [sup['n'], sup['T'], sup['mu'], np.array(sup['points'], float).ravel()]
    ver = os.environ.get('LP_IPM_VER', '2')
    return 'v' + ver + '_' + _code_hash() + _h(*[np.ravel(np.asarray(x, float)) for x in parts])


_CODE = None


def _code_hash():
    """the builder's source is part of the key: an edit to wrench_lp_sa1 / lp._stage / the solver invalidates caches."""
    global _CODE
    if _CODE is None:
        import inspect, lp as L, wrench_lp as WL
        mods = [inspect.getsource(WL.wrench_lp_sa1), inspect.getsource(L._stage)]
        for nm in ('block_ipm2', 'block_ipm'):
            try: mods.append(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), nm + '.py')).read())
            except OSError: pass
        _CODE = hashlib.sha1('\n'.join(mods).encode()).hexdigest()[:8]
    return _CODE


def _capture(B):
    """one stage-LP build with linprog captured; returns (c, A_ub, b_ub, A_eq, b_eq, bounds, V)."""
    import scipy.optimize as so
    import lp as L
    got = {}

    class _R:
        x = None; status = 1; message = 'captured'; fun = 0.

    def fake(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, **kw):
        got.update(c=np.asarray(c, float), Aub=sp.csr_matrix(A_ub), bub=np.asarray(b_ub, float), Aeq=sp.csr_matrix(A_eq),
                   beq=np.asarray(b_eq, float), bounds=np.asarray(bounds, float), V=dict(sys._getframe(1).f_locals['V']))
        return _R()
    orig = so.linprog; so.linprog = fake
    try:
        L._stage((B, B['N'] - 1))
    finally:
        so.linprog = orig
    return got


def _maps(V, S, P):
    """index maps from the builder's variable map: bound columns and output columns."""
    ia = np.array([[V[('a', 0, i, j)] for j in range(P)] for i in range(S)])
    iy = np.array([(j, k[3], k[4]) for k, j in V.items() if k[0] == 'Y' and k[3] != k[2][0]], int).reshape(-1, 3)
    isn = np.array([j for k, j in V.items() if k[0] == 'Sn'], int)
    ref = [(0, j) for j in list(range(P)) + [-1]]
    ifn = np.array([[[V[('Fn', 0, w, i, j)] for w in ref] for j in range(P)] for i in range(S)])
    iep = np.array([j for k, j in V.items() if k[0] == 'ep']); iem = np.array([j for k, j in V.items() if k[0] == 'em'])
    return dict(ia=ia, iy=iy, isn=isn, ifn=ifn, iep=iep, iem=iem)


def _bounds(B, mp, lb0, ub0):
    """per-stage (lb, ub), matching lp._stage + wrench_lp_sa1 (check_bounds)."""
    N = B['N']; LB = np.repeat(lb0[None], N, 0); UB = np.repeat(ub0[None], N, 0); iy = mp['iy']
    for k in range(N):
        avail = ~(np.asarray(B['reach']) > k)
        UB[k, mp['ia']] = np.where(avail, 1., 0.)
        if len(iy): UB[k, iy[:, 0]] = np.where(avail[iy[:, 1], iy[:, 2]], np.inf, 0.)
        if len(mp['isn']): UB[k, mp['isn']] = np.inf if B['rest'][k] else 0.
    return LB, UB


def _groups(V, n):
    grp = np.full(n, -1); worlds = {}
    for key, j in V.items():
        if key[0] in ('a', 'da'): continue
        grp[j] = worlds.setdefault(key[2], len(worlds))
    return grp


def get_struct(B, verbose=False):
    """structure for B's task: in-process cache, then disk cache, else build (one stage build + solver setup)."""
    key = struct_key(B)
    if key in _STRUCT: return key, _STRUCT[key]
    cd = _cache_dir(); fn = os.path.join(cd, f'struct_{key}.pkl') if cd else None
    t0 = time.perf_counter()
    if fn and os.path.exists(fn):
        try:
            with open(fn, 'rb') as f: st = pickle.load(f)
            st['t_struct'] = time.perf_counter() - t0; st['src'] = 'disk'; _STRUCT[key] = st
            return key, st
        except Exception as e:
            print('lp_ipm: struct cache unreadable, rebuilding:', e, flush=True)
    cap = _capture(B); V = cap['V']; n = len(cap['c'])
    if os.environ.get('LP_IPM_VER', '2') == '1':
        import block_ipm as BI; solver = BI.from_scipy(cap['c'], cap['Aub'], cap['bub'], cap['Aeq'], cap['beq'], _groups(V, n))
    else:
        import block_ipm2 as BI
        mp = _maps(V, len(B['slots']), len(B['R'])); lb0, ub0 = cap['bounds'][:, 0], cap['bounds'][:, 1]
        vary = np.zeros(n, bool); vary[mp['ia'].ravel()] = True; vary[mp['iy'][:, 0]] = True; vary[mp['isn']] = True
        ub_t = ub0.copy(); ub_t[mp['ia'].ravel()] = 1.; ub_t[mp['iy'][:, 0]] = np.inf; ub_t[mp['isn']] = np.inf   # loosest over seeds
        fixed0 = (lb0 == 0) & (ub0 == 0) & ~vary if os.environ.get('LP_IPM_FIX0', '0') == '1' else None
        solver = BI.from_scipy(cap['c'], cap['Aub'], cap['bub'], cap['Aeq'], cap['beq'], _groups(V, n), fixed0=fixed0, lb_t=lb0, ub_t=ub_t)
    st = dict(solver=solver, maps=_maps(V, len(B['slots']), len(B['R'])), lb0=cap['bounds'][:, 0], ub0=cap['bounds'][:, 1], n=n)
    if fn:
        tmp = fn + f'.{os.getpid()}.tmp'
        with open(tmp, 'wb') as f: pickle.dump(st, f)
        os.replace(tmp, fn)
    st['t_struct'] = time.perf_counter() - t0; st['src'] = 'built'; _STRUCT[key] = st
    if verbose: print(f'  lp_ipm: built structure {key} in {st["t_struct"]:.1f}s', flush=True)
    return key, st


def _sol_path(key, bh):
    cd = _cache_dir(); return os.path.join(cd, f'sol_{key}_{bh}.npz') if cd else None


def solve_many(Bs, tol=None, n_gondzio=None, verbose=False):
    """stage-LP priors for several seeds (B dicts) of tasks; one batched GPU solve over all uncached distinct LPs."""
    _jax_cache(); t0 = time.perf_counter()
    tol = tol or float(os.environ.get('LP_IPM_TOL', '1e-4')); n_gondzio = int(os.environ.get('LP_IPM_GONDZIO', '2')) if n_gondzio is None else n_gondzio
    per = []; todo = {}            # (key, bh) -> (lb, ub)
    for B in Bs:
        key, st = get_struct(B, verbose)
        LB, UB = _bounds(B, st['maps'], st['lb0'], st['ub0'])
        bhs = [_h(LB[k], UB[k]) for k in range(B['N'])]
        for k, bh in enumerate(bhs):
            kk = (key, bh)
            if kk in _SOL or kk in todo: continue
            p = _sol_path(key, bh)
            if p and os.path.exists(p):
                try:
                    z = np.load(p); sol = {f: z[f] for f in z.files}
                    if np.nanmax(sol['err']) <= RETRY_ERR or int(sol.get('retried', 0)): _SOL[kk] = sol; continue
                except Exception: pass
            todo[kk] = (LB[k], UB[k])
        per.append((key, st, bhs))
    t_prep = time.perf_counter() - t0; t_solve = 0.; nsolved = len(todo)
    by_key = {}
    for (key, bh), lu in todo.items(): by_key.setdefault(key, []).append((bh, lu))
    def run(solver, LBs, UBs, settings):
        nb0 = len(LBs); nb = next((b for b in BUCKETS if b >= nb0), nb0); pad = np.r_[np.arange(nb0), np.zeros(nb - nb0, int)]
        if os.environ.get('LP_IPM_VER', '2') == '1':
            X, info = solver.solve(LBs[pad], UBs[pad], tol=settings['tol'], reg_p=settings['reg_p'], reg_d=settings['reg_d'])
        else:
            X, info = solver.solve(LBs[pad], UBs[pad], **settings)
        return np.array(X[:nb0]), {k: np.array(v[:nb0]) for k, v in info.items() if isinstance(v, np.ndarray)}
    nretry = 0
    for key, items in by_key.items():
        st = _STRUCT[key]; solver = st['solver']; mp = st['maps']
        LBs = np.array([lu[0] for _, lu in items]); UBs = np.array([lu[1] for _, lu in items])
        t1 = time.perf_counter()
        X, info = run(solver, LBs, UBs, dict(tol=tol, n_gondzio=n_gondzio, reg_p=1e-8, reg_d=1e-6))
        emax = np.where(np.isfinite(info['err']).all(1), info['err'].max(1), np.inf)
        retried = np.zeros(len(items), bool)
        bad = np.nonzero(emax > RETRY_ERR)[0]
        if len(bad):                       # conservative re-solve of the stalled LPs; keep whichever is better
            X2, info2 = run(solver, LBs[bad], UBs[bad], RETRY_SETTINGS)
            e2 = np.where(np.isfinite(info2['err']).all(1), info2['err'].max(1), np.inf)
            for q2, q in enumerate(bad):
                retried[q] = True
                if e2[q2] < emax[q]:
                    X[q] = X2[q2]; emax[q] = e2[q2]
                    for k_ in info: info[k_][q] = info2[k_][q2]
            nretry += len(bad)
        t_solve += time.perf_counter() - t1
        for q, (bh, _) in enumerate(items):
            x = X[q]
            sol = dict(a=x[mp['ia']], fn=x[mp['ifn']].sum(-1), slack=np.array(np.abs(x[mp['iep']] - x[mp['iem']]).sum()),
                       obj=np.array(info['obj'][q]), err=info['err'][q], iters=np.array(info['iters'][q]), retried=np.array(int(retried[q])))
            _SOL[(key, bh)] = sol
            p = _sol_path(key, bh)
            if p and np.isfinite(x).all():
                np.savez(p + '.tmp.npz', **sol); os.replace(p + '.tmp.npz', p)
    outs = []
    for (key, st, bhs) in per:
        sols = [_SOL[(key, bh)] for bh in bhs]
        err = np.array([s['err'] for s in sols]); ok = np.isfinite(err).all() and err.max() <= 1e-2
        a = np.stack([s['a'] for s in sols]); fn = np.stack([s['fn'] for s in sols]); slack = np.array([float(s['slack']) for s in sols])
        outs.append(dict(status='ok' if np.isfinite(a).all() else 'ipm failed', ipm_ok=bool(ok), err=err, a=a, fn=fn, slack=slack,
                         stage_obj=np.array([float(s['obj']) for s in sols]), iters=np.array([int(s['iters']) for s in sols]),
                         n_distinct=len(set(bhs)), struct_src=st.get('src'), nvar=st['n'] * len(bhs)))
    wall = time.perf_counter() - t0
    for o in outs: o.update(wall=wall / len(outs), wall_total=wall, t_prep=t_prep, t_solve=t_solve, n_solved=nsolved, n_retried=nretry)
    if verbose: print(f'  lp_ipm: {len(Bs)} seeds, {nsolved} LPs solved (rest cached), prep {t_prep:.2f}s solve {t_solve:.2f}s total {wall:.2f}s', flush=True)
    return outs


def warm(Bs, n_seeds=None, struct_only=False):
    """load (or compile) the solver executables solve_many will need, without solving.  Bs: the seeds built so far (all
    of the same task); the batch size is extrapolated to n_seeds from their distinct bound patterns (cross-seed
    duplicates make it grow sublinearly, so this tends to over-estimate; cached solutions are ignored).
    struct_only: just load/build the LP structure.  Returns dict(t, nb, err).  Thread-safe w.r.t. CPU work; never raises."""
    t0 = time.perf_counter(); out = {}
    try:
        _jax_cache()
        key, st = get_struct(Bs[0])
        if not struct_only:
            pats = set()
            for B in Bs:
                LB, UB = _bounds(B, st['maps'], st['lb0'], st['ub0']); pats |= {_h(LB[k], UB[k]) for k in range(B['N'])}
            n = int(np.ceil(len(pats) * max(1, n_seeds or len(Bs)) / len(Bs)))
            nb = next((b for b in BUCKETS if b >= n), n); out.update(nb=nb, est=n)
            if os.environ.get('LP_IPM_VER', '2') != '1': st['solver'].warm(nb, buckets=BUCKETS)
    except Exception as e:
        out['err'] = f'{type(e).__name__}: {e}'
    out['t'] = time.perf_counter() - t0
    return out


def solve_decomposed_ipm(B, verbose=False, **kw):
    return solve_many([B], verbose=verbose, **kw)[0]


def check_bounds(B):
    """test: _bounds() equals the bounds the builder produces for every stage."""
    import lp as L, scipy.optimize as so
    cap = _capture(B); mp = _maps(cap['V'], len(B['slots']), len(B['R']))
    LB, UB = _bounds(B, mp, cap['bounds'][:, 0], cap['bounds'][:, 1]); bad = []
    for k in range(B['N']):
        got = {}
        def fake(c, bounds=None, **kw):
            got['b'] = np.asarray(bounds, float)
            class R: x = None; status = 1; message = ''; fun = 0.
            return R()
        orig = so.linprog; so.linprog = fake
        try: L._stage((B, k))
        finally: so.linprog = orig
        if not (np.array_equal(got['b'][:, 0], LB[k]) and np.array_equal(got['b'][:, 1], UB[k])): bad.append(k)
    return bad
