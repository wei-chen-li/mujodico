"""S1: batched ALPAS screening of abstract-model problems + IPOPT finetune (the hybrid recipe of NOTES.md 548-582).

  solve_batch(AM, specs, T)  specs = [dict(on, env, pts, nrm, grasp0, objp0[, init])] -> list of solution dicts in the
                             format of AbstractModel.solve (ok, status, iters, viol_by_group, base_rv, base_p, base_R, obj_p,
                             obj_R, cores, forces) + '_raw' (all variables, for warm starts) + 'pinf', 'f'.
                             All problems of the batch (one or several seeds of a task) share one compiled solver.
  finetune(AM, spec, sol, T) IPOPT (AM.solve) warm-started from an ALPAS solution (all variables).
Device: ALPAS runs on the first GPU if there is one (S1_DEVICE=cpu forces CPU); the caller's default device is untouched.
"""
import os, sys, time, dataclasses
import numpy as np
from scipy.spatial.transform import Rotation
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import abstract_jax as AJ   # sets JAX_ENABLE_X64 before jax is imported
import abstract as AB

def _cache():   # persistent compilation cache (node-local, as pace_env's IPPAS cache); must precede the first jax compile
    import jax
    d = os.path.join(os.environ.get('IPPAS_JAX_CACHE', os.path.expanduser('~/.cache/mujodico_ippas')), 's1_xla')
    os.makedirs(d, exist_ok=True); jax.config.update('jax_compilation_cache_dir', d)
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 1.0)
    try: jax.config.update('jax_persistent_cache_min_entry_size_bytes', 0)
    except Exception: pass


_cache()
MAX_ITERS = int(os.environ.get('S1_ALPAS_ITERS', '600'))
CHUNK = int(os.environ.get('S1_CHUNK', '50'))
MIN_BATCH = int(os.environ.get('S1_MIN_BATCH', '8'))
_SOLVERS = {}


def _device():
    import jax
    if os.environ.get('S1_DEVICE', 'gpu') == 'gpu':
        try: return jax.devices('gpu')[0]
        except RuntimeError: pass
    return jax.devices('cpu')[0]


class _Batched:
    """one compiled batched ALPAS solver per model structure (AbstractJax.key)."""

    def __init__(self, MJ, p_example):
        import jax, jax.numpy as jp
        from tap_sos_jax import alpas_fast
        self.jax, self.jp, self.MJ = jax, jp, MJ; self.N = MJ.N
        self.opt = alpas_fast.Options(max_iters=MAX_ITERS, hess=os.environ.get('S1_HESS', 'gn'), reg=float(os.environ.get('S1_REG', '1e-6')),
                                      parallel='auto', tol_p=float(os.environ.get('S1_TOLP', '1e-6')), tol_d=float(os.environ.get('S1_TOLD', '1e-4')),
                                      tol_d_loose=1e-3, tol_df=1e-9, tol_c=1e-6, mu_min=1e-9)
        pe = jax.tree.map(jp.asarray, p_example)
        self.solver = alpas_fast.AlpasFast(MJ.l, MJ.lf, MJ.g, MJ.h, None, MJ.N, MJ.nx, MJ.nu, pe)
        self.ge, self.gi = MJ.groups(p_example)
        self.cls = jp.arange(MJ.N); self._fn = {}
        self._rows = jax.jit(jax.vmap(lambda X, U, p: jax.vmap(lambda x, u, y, c: (MJ.g(x, u, y, c, p), MJ.h(x, u, y, c, p)))(X[:-1], U, X[1:], jp.arange(MJ.N))))

    def fn(self, K):
        jax, jp = self.jax, self.jp
        if K not in self._fn:
            opt = dataclasses.replace(self.opt, max_iters=K)
            def f(p, x0, X, U, lam, nu, nuf, mu):
                return self.solver.solve(p, x0, self.cls, X, U, (lam, jp.zeros(0)), (nu, nuf), mu, opt)
            self._fn[K] = jax.jit(jax.vmap(f))
        return self._fn[K]

    def solve(self, P, X0, U0, K=CHUNK, max_iters=MAX_ITERS, log=print):
        jp = self.jp; s = self.solver; B = len(X0); N = self.N
        st = dict(X=np.stack(X0), U=np.stack(U0), L=np.zeros((B, N, s.ng)), nu=np.zeros((B, N, s.nh)), nuf=np.zeros((B, s.nhf)),
                  mu=np.full(B, self.opt.mu0), f=np.full(B, np.nan), pinf=np.full(B, np.nan), dinf=np.full(B, np.nan))
        iters = np.zeros(B, int); conv = np.zeros(B, bool); calls = 0; t0 = time.perf_counter(); fn = self.fn(K)
        while True:
            act = np.nonzero(~conv & (iters < max_iters))[0]
            if len(act) == 0: break
            nb = 1 << int(np.ceil(np.log2(max(len(act), MIN_BATCH))))   # fixed small shapes -> one compile (persistent cache)
            idx = np.concatenate([act, np.full(nb - len(act), act[0])])
            pb = {k: jp.asarray(np.stack([P[i][k] for i in idx])) for k in P[0]}
            r = fn(pb, jp.asarray(st['X'][idx, 0]), jp.asarray(st['X'][idx]), jp.asarray(st['U'][idx]), jp.asarray(st['L'][idx]),
                   jp.asarray(st['nu'][idx]), jp.asarray(st['nuf'][idx]), jp.asarray(st['mu'][idx]))
            n = len(act); calls += 1
            st['X'][act] = np.asarray(r['X'])[:n]; st['U'][act] = np.asarray(r['U'])[:n]; st['mu'][act] = np.asarray(r['mu'])[:n]
            st['L'][act] = np.asarray(r['lam'][0])[:n]; st['nu'][act] = np.asarray(r['nu'][0])[:n]; st['nuf'][act] = np.asarray(r['nu'][1])[:n]
            iters[act] += np.asarray(r['iters'])[:n]; conv[act] = np.asarray(r['converged'])[:n]
            for k_ in ('f', 'pinf', 'dinf'): st[k_][act] = np.asarray(r[k_])[:n]
            if log: log(f'  ALPAS call {calls}: batch {nb} ({n} active), converged {conv.sum()}/{B}, t {time.perf_counter() - t0:.1f}s')
        return st, iters, conv

    def rows(self, X, U, P):
        jp = self.jp
        pb = {k: jp.asarray(np.stack([p[k] for p in P])) for k in P[0]}
        g, h = self._rows(jp.asarray(np.stack(X)), jp.asarray(np.stack(U)), pb)
        return np.asarray(g), np.asarray(h)


def _get(MJ, p_example):
    if MJ.key not in _SOLVERS: _SOLVERS[MJ.key] = _Batched(MJ, p_example)
    return _SOLVERS[MJ.key]


def _viol_groups(AM, MJ, Bt, g, h, raw, mg):
    """worst violation per abstract.py tag group (abstract.py units), incl. the knot-0 reach / rigid rows."""
    worst = {}
    unscale = {'fn_min': mg, 'env slide': mg}
    for names, vals in ((Bt.ge, np.abs(g)), (Bt.gi, np.maximum(h, 0))):
        for j, n in enumerate(names):
            if n is None: continue
            worst[n] = max(worst.get(n, 0.0), float(vals[:, j].max()) * unscale.get(n, 1.0))
    C0 = raw['C'][0]
    for i, gg in enumerate(AM.slots):
        mu_, U, lo, hi = AM.reach[gg]; v = U @ (C0[i] - mu_); worst['reach'] = max(worst.get('reach', 0.0), float(np.maximum(lo - v, 0).max()), float(np.maximum(v - hi, 0).max()))
    for a, b, v in AM.rigid: worst['rigid'] = max(worst.get('rigid', 0.0), float(np.abs(C0[a] - C0[b] - v).max()))
    return {k: round(v, 5) for k, v in worst.items()}


def to_solution(AM, MJ, raw, on, extra):
    """format of AbstractModel.solve from the raw variables."""
    o = AM.o; R0o = Rotation.from_quat(np.roll(o['start'][3:], -1)).as_matrix(); N, Sn = on.shape
    Rbs = np.array([Rotation.from_rotvec(raw['BR'][k]).as_matrix() @ AM.B0R for k in range(N + 1)])
    cores = raw['BP'][:, None, :] + np.einsum('kij,ksj->ksi', Rbs, raw['C'])
    out = dict(extra)
    out.update(base_rv=raw['BR'].copy(), base_p=raw['BP'].copy(), base_R=Rbs, obj_p=raw['OP'].copy(),
               obj_R=np.array([Rotation.from_rotvec(raw['OR'][k]).as_matrix() @ R0o for k in range(N + 1)]), cores=cores,
               forces={(k, i): raw['F'][k, i].copy() for k in range(N) for i in range(Sn) if on[k, i]}, _raw=raw)
    return out


def solve_batch(AM, specs, T, max_iters=None, log=print, AMs=None):
    """batched ALPAS over specs (all with the same N). AMs: optional per-spec AbstractModel (several seeds of one task in
    one batch; they must share the model structure); default AM for all."""
    import jax
    AMs = AMs or [AM] * len(specs)
    N = specs[0]['on'].shape[0]
    MJs = [AJ.AbstractJax(a, N) for a in AMs]
    P, X0, U0, mgs = [], [], [], []
    gp_cache = {}
    for MJ, sp in zip(MJs, specs):
        k_ = id(MJ.AM)
        if k_ not in gp_cache: gp_cache[k_] = MJ.geom_params(T)
        p = dict(gp_cache[k_]); p.update(MJ.sched_params(sp['on'], sp['env'])); P.append(p)
        v = sp.get('init') or MJ.initial_guess(sp['on'], T, pts=sp.get('pts'), nrm=sp.get('nrm'), env=sp['env'], grasp0=sp.get('grasp0'), objp0=sp.get('objp0'))
        X, U = MJ.to_xu(v, p['mg']); X0.append(X); U0.append(U); mgs.append(p['mg'])
    keys = {MJ.key for MJ in MJs}; assert len(keys) == 1, 'one model structure per batch'
    dev = _device(); t0 = time.perf_counter()
    with jax.default_device(dev):
        Bt = _get(MJs[0], P[0])
        st, iters, conv = Bt.solve(P, X0, U0, max_iters=MAX_ITERS if max_iters is None else max_iters, log=log)
        g, h = Bt.rows(list(st['X']), list(st['U']), P)
    t_solve = time.perf_counter() - t0
    out = []
    for b, (MJ, sp) in enumerate(zip(MJs, specs)):
        raw = MJ.from_xu(st['X'][b], st['U'][b], mgs[b])
        vg = _viol_groups(MJ.AM, MJ, Bt, g[b], h[b], raw, mgs[b])
        ok = bool(conv[b]) and np.isfinite(st['X'][b]).all()
        extra = dict(ok=ok, status='ALPAS_Converged' if ok else ('ALPAS_NaN' if not np.isfinite(st['X'][b]).all() else 'ALPAS_Max_Iter'),
                     iters=int(iters[b]), viol_by_group=vg, pinf=float(st['pinf'][b]), dinf=float(st['dinf'][b]), f=float(st['f'][b]),
                     solver='alpas', batch_s=t_solve)
        if not np.isfinite(st['X'][b]).all():   # unusable: fall back to the initial guess as the raw point
            raw = MJ.from_xu(X0[b], U0[b], mgs[b]); vg = {k: 1e9 for k in vg}; extra['viol_by_group'] = vg
        out.append(to_solution(MJ.AM, MJ, raw, sp['on'], extra))
    return out


# warm start: small barrier and no push of the ALPAS point / slacks away from the bounds
IPOPT_WARM = dict(mu_init=float(os.environ.get('S1_MU_INIT', '1e-6')), bound_push=1e-8, bound_frac=1e-8, slack_bound_push=1e-8, slack_bound_frac=1e-8)
CASADI = {'expand': os.environ.get('S1_EXPAND', '1') == '1'}   # MX -> SX: same NLP, ~3x cheaper IPOPT iterations


def finetune(AM, spec, sol, T, max_iter=1000, verbose=0, ipopt=None):
    """IPOPT (AM.solve, exact Hessian) warm-started from an ALPAS solution: all variables set from sol['_raw']."""
    init = dict(sol['_raw']); init['ipopt'] = dict(IPOPT_WARM, **(ipopt or {})); init['casadi'] = CASADI
    t = time.perf_counter()
    r = AM.solve(spec['on'], T, max_iter=max_iter, verbose=verbose, pts=spec.get('pts'), nrm=spec.get('nrm'), env=spec['env'],
                 grasp0=spec.get('grasp0'), objp0=spec.get('objp0'), init=init)
    r['solver'] = 'alpas+ipopt'; r['ipopt_s'] = time.perf_counter() - t
    return r


def cold(AM, spec, T, max_iter=1000, verbose=0):
    """IPOPT from the standard initial guess (= auto_e2e's solve), with the S1 CasADi options (expand)."""
    t = time.perf_counter()
    r = AM.solve(spec['on'], T, max_iter=max_iter, verbose=verbose, pts=spec.get('pts'), nrm=spec.get('nrm'), env=spec['env'],
                 grasp0=spec.get('grasp0'), objp0=spec.get('objp0'), init=dict(casadi=CASADI))
    r['solver'] = 'ipopt-cold'; r['ipopt_s'] = time.perf_counter() - t
    return r


def vmax(sol):
    return max(sol.get('viol_by_group', {0: 0}).values())
