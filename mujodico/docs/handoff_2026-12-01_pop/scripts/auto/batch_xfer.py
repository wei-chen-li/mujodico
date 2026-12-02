"""S2 (HANDOFF_speed_and_open_issues.md): faster transfer rollouts and static grasp checks, same results as the serial path.

Static grasp checks
  StaticChecker(AM)          AbstractModel.static_grasp with the NLP built once per assignment pattern (region normals
                             and ncos are Opti parameters; the problem, the initial guess and the IPOPT options are the same),
                             so each further call is only the IPOPT solve. check(assign, nreg, ncos) -> same 4-tuple.
  StaticPool(AM, workers)    fork-based process pool of StaticCheckers; prefetch(jobs) submits, get(job) returns the result
                             (computes inline if not prefetched). Create it BEFORE the first sim_true / JAX computation.
  candidate_static(...)      the auto_e2e static-check decision for every scored candidate, consumed in rank order with a
                             bounded look-ahead (the serial loop's decisions, seen_free logic included).

Transfer rollouts
  rollout_batch(task, us_batch, x0=None, device=None)   one jitted vmap(scan(true_step)) call for many control sequences
                             (same law as simtools.sim_true; the JAX CPU device by default).
  rollout_plan_batch(...)    lockstep version of plan.rollout_plan (initial rollout + tracking-ILC passes) over many plans:
                             each pass is one rollout_batch call for all plans.
  TransferPool(...)          process pool that runs auto_e2e.transfer() for many plans at once (bitwise the serial code);
                             the measured transfer cost is IK + control construction (Python), not the rollouts.
See NOTES_S2.md for the measurements and how auto_e2e should call these.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import casadi as ca
from scipy.spatial.transform import Rotation
import abstract as AB


# ------------------------------------------------------------------------------------------------------- static checks
class StaticChecker:
    """AbstractModel.static_grasp, NLP cached per (assignment pattern, max_iter)."""

    def __init__(self, AM, expand=False):
        self.AM = AM; self._cache = {}; self.expand = expand   # expand=True: SX evaluation (faster; not bitwise the serial path)

    def _build(self, assign, max_iter):
        AM = self.AM; o = AM.o
        R0o = Rotation.from_quat(np.roll(o['start'][3:], -1)).as_matrix(); P0 = ca.DM(o['start'][:3]); Ro = ca.DM(R0o)
        opti = ca.Opti(); bp = opti.variable(3); br = opti.variable(3); C = [opti.variable(3) for _ in AM.slots]
        NR = [opti.parameter(3) if assign[i] else None for i in range(len(AM.slots))]; NC = opti.parameter()
        Rb = AB._rodrigues(br) @ ca.DM(AM.B0R); J = 0
        mg = 9.81 * o['mass']; mu = min(float(AM.m.geom_friction[g][0]) for g in o['geoms']) / (1 + AB.MARGIN)
        ftot = ca.DM([0, 0, -mg]); tq = ca.DM.zeros(3); cw = P0 + Ro @ ca.DM(o['com'])
        opti.subject_to(opti.bounded(AM.bp_lo, bp, AM.bp_hi)); opti.subject_to(opti.bounded(AM.br_lo, br, AM.br_hi))
        for i, g in enumerate(AM.slots):
            mu_, U, lo, hi = AM.reach[g]; opti.subject_to(opti.bounded(lo, ca.DM(U) @ (C[i] - mu_), hi))
            pw = bp + Rb @ C[i]; r = AM.rad[g]; opti.subject_to(AM.sdf_env(pw)[0] >= r); d_, gd = AM.sdf_obj(pw, P0, Ro)
            if assign[i]:
                opti.subject_to(d_ == r); n = gd / ca.sqrt(ca.sumsqr(gd) + 1e-12); opti.subject_to(ca.dot(n, Ro @ NR[i]) >= NC)
                f = opti.variable(3); fn = -ca.dot(f, n); t1, t2 = AB._tangents(n); opti.subject_to(fn >= AB.FN_MIN * mg)
                for tt in (t1, t2): opti.subject_to(opti.bounded(-mu * fn, ca.dot(f, tt), mu * fn))
                ftot = ftot + f; tq = tq + ca.cross(pw - r * n - cw, f); J += 1e-3 * ca.sumsqr(f) / mg ** 2
            else: opti.subject_to(d_ >= r + AB.CLEAR)
            J += ca.sumsqr(C[i] - mu_)
        J += AB.W_BROT * ca.sumsqr(br)
        for a, b, v in AM.rigid: opti.subject_to(C[a] - C[b] == v)
        opti.subject_to(ftot / mg == 0); opti.subject_to(tq / (mg * 0.05) == 0)
        opti.minimize(J)
        opti.solver('ipopt', {'print_time': 0, **({'expand': True} if self.expand else {})}, {'max_iter': max_iter, 'print_level': 0, 'tol': 1e-6, 'constr_viol_tol': 1e-6})
        return opti, bp, br, C, NR, NC

    def check(self, assign, nreg, ncos=0.7, max_iter=200):
        AM = self.AM; key = (tuple(bool(a) for a in assign), int(max_iter))
        if key not in self._cache: self._cache[key] = self._build(key[0], max_iter)
        opti, bp, br, C, NR, NC = self._cache[key]
        for i, p in enumerate(NR):
            if p is not None: opti.set_value(p, np.asarray(nreg[i], float))
        opti.set_value(NC, float(ncos))
        # the serial check starts every solve from the same point: x0 = (B0p, 0, reach centres, forces 0), duals 0
        opti.set_initial(opti.x, np.zeros(opti.nx)); opti.set_initial(opti.lam_g, np.zeros(opti.ng))
        opti.set_initial(bp, AM.B0p)
        for i, g in enumerate(AM.slots): opti.set_initial(C[i], AM.reach[g][0])
        try: sol = opti.solve(); ok = True
        except RuntimeError: sol = opti.debug; ok = False
        return ok, np.array(sol.value(bp)).ravel(), np.array(sol.value(br)).ravel(), np.array([np.array(sol.value(c)).ravel() for c in C])


_W = {}


def _w_init(key):
    _W['chk'] = StaticChecker(_POOL_AM[key])


def _w_check(job):
    assign, nreg, ncos = job
    return _W['chk'].check(assign, nreg, ncos=ncos)


_POOL_AM = {}


class StaticPool:
    """process pool of StaticCheckers (fork: workers share the parent's AbstractModel; no rebuild)."""

    def __init__(self, AM, workers=8):
        import multiprocessing as mp
        key = id(AM); _POOL_AM[key] = AM; self.local = StaticChecker(AM); self.res = {}; self.workers = workers
        self.pool = mp.get_context('fork').Pool(workers, initializer=_w_init, initargs=(key,)) if workers > 1 else None

    @staticmethod
    def _key(assign, nreg, ncos):
        return (tuple(bool(a) for a in assign), np.asarray(nreg, float).tobytes(), float(ncos))

    def prefetch(self, jobs):
        for assign, nreg, ncos in jobs:
            k = self._key(assign, nreg, ncos)
            if k in self.res: continue
            job = (np.asarray(assign, bool), np.asarray(nreg, float), float(ncos))
            self.res[k] = self.pool.apply_async(_w_check, (job,)) if self.pool else self.local.check(*job)

    def get(self, assign, nreg, ncos=0.7):
        k = self._key(assign, nreg, ncos)
        if k not in self.res: self.prefetch([(assign, nreg, ncos)])
        r = self.res[k]
        return r.get() if hasattr(r, 'get') else r

    def close(self):
        if self.pool: self.pool.terminate(); self.pool = None


def grasp_inputs(B, c):
    """(assign, nreg) of a scored candidate, as auto_e2e builds them."""
    Pn = len(B['R']); on = c < Pn
    nrm = np.array([B['R'][c[-1, i]]['n'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
    return on[-1], nrm


def candidate_static(pool, B, cands, lookahead=None):
    """generator over candidates in rank order yielding (index, ok, (gp, gr, gc), rejected) with the serial loop's decision:
    primary check (ncos 0.7); if it fails, the fallback (ncos -1); a fallback grasp whose assignment was already used by an
    earlier fallback is rejected (seen_free). Checks for the next `lookahead` candidates (default: pool size) are prefetched
    (primary and fallback both, speculatively). The consumer may stop at any time (same decisions as the serial loop)."""
    la = lookahead if lookahead is not None else max(1, pool.workers)
    jobs = [grasp_inputs(B, c) for c in cands]; seen_free = set()
    for idx in range(len(cands)):
        pool.prefetch([(a, n, nc) for a, n in jobs[idx:idx + la] for nc in (0.7, -1.0)])
        a, n = jobs[idx]
        ok, gp, gr, gc = pool.get(a, n, 0.7)
        if not ok:
            ok, gp, gr, gc = pool.get(a, n, -1.0)
            if not ok or tuple(a) in seen_free: yield idx, False, None, True; continue
            seen_free.add(tuple(a))
        yield idx, True, (gp, gr, gc), False


# ------------------------------------------------------------------------------------------------------ true-law rollouts
_ROLL = {}


def rollout_batch(task, us_batch, x0=None, device=None):
    """true-law rollouts of many control sequences in one jitted vmap(scan(true_step)) call. us_batch (B, H, nu);
    x0 None (task.x_0), (nx,) or (B, nx). Returns states (B, H+1, nx). Same law as simtools.sim_true (judge flags must be
    enabled before, as for sim_true). device: a jax device (default: CPU, as sim_true)."""
    import jax, jax.numpy as jp
    trans = _light_build(task)[0]; full = trans.true_step
    dev = device or jax.devices('cpu')[0]; key = (id(trans), str(dev))
    if key not in _ROLL:
        def f1(x0_, us_):
            def step(x, u): xn, _ = full(x, u, jp.asarray(0.0)); return xn, xn
            _, xs = jax.lax.scan(step, x0_, us_); return jp.concatenate([x0_[None], xs])
        _ROLL[key] = jax.jit(jax.vmap(f1, in_axes=(0, 0)))
    us_batch = np.asarray(us_batch, np.float64); Bn = us_batch.shape[0]
    x0 = np.asarray(task.x_0 if x0 is None else x0, np.float64)
    if x0.ndim == 1: x0 = np.broadcast_to(x0, (Bn, x0.size))
    with jax.default_device(dev):
        return np.asarray(_ROLL[key](jp.asarray(x0), jp.asarray(us_batch)))


def rollout_plan_batch(S, items, IKs, sim_batch=None, passes=3):
    """lockstep plan.rollout_plan over many plans (the auto_e2e settings: no arrival delay, no sync): initial rollout +
    `passes` tracking-ILC passes, each pass one batched rollout for all plans. items: list of dict(B, X, cand, cps, path,
    forces). sim_batch(task, us_list) -> list of state arrays (default: rollout_batch). Returns [(us, Xs, info)]."""
    import plan as PL
    assert os.environ.get('AUTO_SYNC', '0') == '0'
    m = S.m; task = S.task
    sim_batch = sim_batch or (lambda t, U: list(rollout_batch(t, np.stack(U))))
    st = []
    for it in items:
        us, Q, tw = PL.controls(S, it['B'], IKs, it['X'], it['cand'], None, it['cps'], it['path'], 0.0, forces=it['forces'])
        st.append(dict(us=us, Q=Q, tw=tw, corr=None))
    Xs = sim_batch(task, [s['us'] for s in st])
    for s, it, X in zip(st, items, Xs):
        s['Xs'] = np.asarray(X); Bp = it['B']
        chains = {g: {j for j in IKs.joints if PL._is_anc(m, m.jnt_bodyid[j], m.geom_bodyid[g])} for g in Bp['slots']}
        s['chains'] = chains; s['shared'] = set.intersection(*chains.values())
    for p in range(passes):
        for s, it in zip(st, items):
            Bp = it['B']; cand = it['cand']
            qact = s['Xs'][1:, IKs.qadr]; e = s['Q'] - qact; dtk = task.horizon * m.opt.timestep / Bp['N']; tkk = Bp['tk'] if 'tk' in Bp else np.arange(Bp['N'] + 1) * dtk
            for c, jid in enumerate(IKs.joints):
                if jid in s['shared']: continue
                for i, g in enumerate(Bp['slots']):
                    if jid in s['chains'][g]:
                        kk = np.clip(np.searchsorted(tkk, s['tw'], side='right') - 1, 0, Bp['N'] - 1); mask = cand[kk, i] < len(Bp['R'])
                        e[mask, c] = 0.0
            s['corr'] = e if s['corr'] is None else s['corr'] + e
            s['us'], s['Q'], s['tw'] = PL.controls(S, Bp, IKs, it['X'], cand, None, it['cps'], it['path'], 0.0, track_corr=s['corr'], forces=it['forces'])
        Xs = sim_batch(task, [s['us'] for s in st])
        for s, X in zip(st, Xs): s['Xs'] = np.asarray(X)
    return [(s['us'], s['Xs'], dict(lift_delay=0.0, arrivals=[], shift={})) for s in st]


# ----------------------------------------------------------------------------------------------------- transfer (batched)
_CTX = {}


def _ik_run(S, AM, IKs, on, sol, corr):
    """the IK half of auto_e2e.transfer.run(corr) (identical code, AUTO_TRACE output omitted)."""
    import plan as PL
    N = on.shape[0]; k_lift = int(np.argmax(on.any(1))) + 1
    w = np.clip((np.arange(N + 1) - k_lift) / max(N - k_lift, 1), 0, 1)
    import auto_e2e as E_
    cp_ = [E_.corr_pose(sol, k, w[k], corr) for k in range(N + 1)]; path = [(P_, R_) for P_, R_, _ in cp_]
    x = IKs.q0[IKs.qadr].copy(); X = [x.copy()]; cps = {}; errs = []
    for k in range(1, N + 1):
        P, R = path[k]; tg = {}
        for i, g in enumerate(AM.slots):
            c = cp_[k][2](sol['cores'][k, i])
            if on[k - 1, i]:
                dv, gv = AM.f_obj(c, P, R); n = np.array(gv).ravel(); n /= np.linalg.norm(n)
                tg[g] = c - PL.SQ_GEO * n; cps[(k - 1, i)] = (R.T @ (c - AM.rad[g] * n - P), R.T @ n)
            else: tg[g] = c
        x, e = IKs.solve(x, (P, R), tg, []); X.append(x.copy()); errs.append(e)
    return np.array(X), cps, path, errs


def _p_init(key):
    _CTX['ctx'] = dict(_POOL_AM[key]); _W['chk'] = StaticChecker(_CTX['ctx']['AM'])
    if _CTX['ctx'].get('fast_ik'): _CTX['ctx']['IKs'] = FastIK(_CTX['ctx']['IKs'])


def _p_ik(job):
    c = _CTX['ctx']; on, sol, corr = job
    return _ik_run(c['S'], c['AM'], c['IKs'], on, sol, corr)


class SeedPool:
    """one fork pool per seed for static checks AND transfer IK. Create after Scene / Kin / AbstractModel / IK are built
    and BEFORE the first sim_true call (fork after JAX has run is unsafe; workers never touch JAX)."""

    def __init__(self, S, AM, IKs, workers=8, fast_ik=True):
        import multiprocessing as mp
        key = ('seed', id(AM)); _POOL_AM[key] = dict(S=S, AM=AM, IKs=IKs, fast_ik=fast_ik); self.S, self.AM = S, AM
        self.IKs = FastIK(IKs) if fast_ik else IKs
        self.workers = workers; self.local = StaticChecker(AM); self.res = {}
        self.pool = mp.get_context('fork').Pool(workers, initializer=_p_init, initargs=(key,)) if workers > 1 else None

    prefetch = StaticPool.prefetch; get = StaticPool.get; _key = staticmethod(StaticPool._key); close = StaticPool.close

    def ik_many(self, jobs):
        if self.pool is None: return [_ik_run(self.S, self.AM, self.IKs, *j) for j in jobs]
        return self.pool.map(_p_ik, jobs, chunksize=1)


def transfer_batch(pool, S, AM, IKs, B, plans, sim_true, metric, fine=2, batched_rollouts=False):
    """auto_e2e.transfer for many plans [(on, sol), ...] -> [(us, out)], same results. IK of every plan (and every
    final-position-correction pass) runs in the pool's workers in parallel; the rollouts run in this process (serial
    sim_true per plan, bitwise the serial path; batched_rollouts=True uses rollout_plan_batch / rollout_batch instead)."""
    import plan as PL, auto_e2e as E, bench_tasks as T
    m = S.m; oa = S.objects[0]['qadr']; goal = S.objects[0]['goal'][:3]
    ctx = []
    for on, sol in plans:
        N = on.shape[0]; k_lift = int(np.argmax(on.any(1))) + 1
        Bc = dict(B); Bc['k_lift'] = k_lift; Bc['rest'] = [False] * N
        ctx.append(dict(on=on, sol=sol, Bc=Bc, cand=np.where(on, 0, len(B['R']))))

    def roll(idx, iks):
        items = []
        for i, (X, cps, path, errs) in zip(idx, iks):
            c = ctx[i]; Bk = c['Bc']
            if E.PACE: Bk = dict(c['Bc']); Bk['tk'], _ = PL.knot_times(X, PL.joint_speed_limits(S, IKs), S.task.horizon * S.m.opt.timestep)
            items.append(dict(B=Bk, X=X, cand=c['cand'], cps=cps, path=path, forces=c['sol']['forces']))
        if batched_rollouts and E.MAX_DELAY == 0:
            res = rollout_plan_batch(S, items, IKs, passes=E.ILC_PASSES)
        else:
            res = [PL.rollout_plan(S, it['B'], IKs, it['X'], it['cand'], None, it['cps'], it['path'], sim_true, metric, forces=it['forces'],
                                   max_delay=E.MAX_DELAY, passes=E.ILC_PASSES) for it in items]
        return [(us, Xs, iks_[3]) for (us, Xs, _), iks_ in zip(res, iks)]

    idx = list(range(len(ctx)))
    r0 = roll(idx, pool.ik_many([(c['on'], c['sol'], np.zeros(6)) for c in ctx]))
    for c, (us, Xs, errs) in zip(ctx, r0):
        c.update(corr=np.zeros(6), us=us, Xs=Xs, errs=errs, fin0=float(metric(S.task, Xs[-1])), npos=0, active=True)
    for it in range(E.FPOS_PASSES):   # guarded final-position correction, lockstep over plans
        idx, jobs = [], []
        for i, c in enumerate(ctx):
            if not c['active'] or c['fin0'] < 0.01 or not np.isfinite(c['Xs'][-1]).all(): c['active'] = False; continue
            c2 = E.next_corr(S, c['corr'], c['Xs'][-1])
            if not E.corr_ok(c2): c['active'] = False; continue
            c['c2'] = c2; idx.append(i); jobs.append((c['on'], c['sol'], c2))
        if not idx: break
        for i, (us2, Xs2, errs2) in zip(idx, roll(idx, pool.ik_many(jobs))):
            c = ctx[i]; f2 = float(metric(S.task, Xs2[-1]))
            if not f2 < c['fin0']: c['active'] = False; continue
            c.update(corr=c['c2'], us=us2, Xs=Xs2, errs=errs2, fin0=f2, npos=it + 1)
    outs = []
    for c in ctx:
        fin = float(metric(S.task, c['Xs'][-1])); out = dict(final=fin, ok=fin < 0.01, ik_err_max=float(max(c['errs'])), fpos=c['npos'])
        if out['ok'] and fine:
            nm = type(S.task).__name__; fname = nm + f'F{fine}T'
            if fname not in T.TASKS:
                import xfer_tool
                if hasattr(T.TASKS[nm], 'DT'): xfer_tool.fine_alg(nm, fine)
                else:
                    import pace_tasks; pace_tasks.fine_tc(nm, fine)
            Xf = np.asarray(sim_true(T.TASKS[fname](S.seed), np.repeat(c['us'], fine, 0)))[::fine]; out['final_fine'] = float(metric(S.task, Xf[-1]))
        outs.append((c['us'], out))
    return outs


# ------------------------------------------------------------------------------------------------- exact faster IK / sim
class FastIK:
    """plan.IK with the same arithmetic and less Python overhead (bitwise the same solve): the object quaternion is
    computed once per solve (plan.IK.set converts the rotation matrix in every residual call), slot cores once per geom per
    residual, environment geom frames once per solve. Wraps an existing plan.IK (shares its MjData)."""

    def __init__(self, ik):
        self.ik = ik
        for k in ('S', 'm', 'd', 'o', 'joints', 'qadr', 'dadr', 'lo', 'hi', 'q0', 'slots', 'rad', 'env_pairs', 'mid', 'rng'): setattr(self, k, getattr(ik, k))
        self._lin = {n: np.linspace(-1, 1, n) for n in (3, 9)}
        envg = {}
        for g, e in self.env_pairs: envg.setdefault(g, []).append(e)
        self._envg = list(envg.items())   # env_pairs is grouped by g (built g-major), order preserved
        assert [(g, e) for g, es in self._envg for e in es] == list(self.env_pairs)
        self.last_env = 0.0

    def set(self, x, obj_pose):
        self.ik.set(x, obj_pose)

    def _set_q(self, x, P, quat):
        q = self.q0.copy(); q[self.qadr] = x; oa = self.o['qadr']
        q[oa:oa + 3] = P; q[oa + 3:oa + 7] = quat
        self.d.qpos[:] = q; import mujoco; mujoco.mj_kinematics(self.m, self.d)

    def solve(self, x_prev, obj_pose, targets, free, reg=0.05, lim=0.003, ref=None):
        if free: return self.ik.solve(x_prev, obj_pose, targets, free, reg=reg, lim=lim, ref=ref)   # (not used by transfer)
        from scipy.optimize import least_squares
        from scene import sdf_world
        from kin import slot_core
        import mujoco
        G = mujoco.mjtGeom; m, d = self.m, self.d
        quat = np.roll(Rotation.from_matrix(obj_pose[1]).as_quat(), 1); P = obj_pose[0]
        tl = []
        for g, tg in targets.items():
            t = int(m.geom_type[g]); s = m.geom_size[g]
            tl.append((g, tg, t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER), float(s[1]) if t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER) else 0.0))
        # environment geoms do not move with x: frames read once (same values mj_kinematics writes every call)
        self._set_q(np.clip(x_prev, -np.inf, np.inf), P, quat)
        ef = {e: (d.geom_xmat[e].reshape(3, 3).copy(), d.geom_xpos[e].copy(), m.geom_size[e], int(m.geom_type[e])) for _, es in self._envg for e in es}
        envmov = any(m.body_weldid[m.geom_bodyid[e]] != 0 for e in ef)
        cores3 = {}
        for g, es in self._envg:
            t = int(m.geom_type[g]); s = m.geom_size[g]
            cores3[g] = (t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER), np.linspace(-s[1], s[1], 3)[:, None] if t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER) else None)
        ref_ = x_prev if ref is None else ref; mid, rng_ = self.mid, self.rng

        def sdf(e, p):
            if envmov: return sdf_world(m, d, e, p)
            R, xp, s, t = ef[e]; q = R.T @ (np.asarray(p) - xp)
            if t == G.mjGEOM_PLANE: return q[2]
            if t == G.mjGEOM_BOX:
                e_ = np.abs(q) - s[:3]; return np.linalg.norm(np.maximum(e_, 0)) + min(e_.max(), 0)
            return sdf_world(m, d, e, p)

        def res(x):
            self._set_q(x, P, quat); out = []
            for g, tg, seg, h in tl:
                c = d.geom_xpos[g]
                if seg:
                    R = d.geom_xmat[g].reshape(3, 3); a = c + (-h) * R[:, 2]; b = c + h * R[:, 2]
                    ab = b - a; s_ = np.clip(np.dot(tg - a, ab) / max(ab @ ab, 1e-12), 0, 1); cp = a + s_ * ab
                else: cp = c.copy()
                out += list(30 * (cp - tg))
            for g, es in self._envg:
                c_, r = slot_core(m, d, g, 3)
                for e in es:
                    for p in c_: out.append(1000 * max(0.0, r - sdf(e, p)))
            return np.r_[out, reg * (x - ref_), lim * (x - mid) / rng_]
        lo = np.where(np.isfinite(self.lo), self.lo, -np.inf); hi = np.where(np.isfinite(self.hi), self.hi, np.inf)
        x0 = np.clip(x_prev, lo + 1e-6, hi - 1e-6)
        sol = least_squares(res, x0, bounds=(lo, hi), max_nfev=300, xtol=1e-10, ftol=1e-12)
        self.ik.set(sol.x, obj_pose); err = 0.0
        self.last_env = max([max(0.0, slot_core(m, d, g, 3)[1] - sdf_world(m, d, e, p)) for g, e in self.env_pairs for p in slot_core(m, d, g, 3)[0]] or [0.0])
        self.ik.last_env = self.last_env
        for g, tg in targets.items():
            c, _ = slot_core(m, d, g, 9); err = max(err, float(np.min(np.linalg.norm(c - tg, axis=1)) if len(c) == 1 else 0.0))
            if len(c) > 1:
                a, b = c[0], c[-1]; ab = b - a; s = np.clip(np.dot(tg - a, ab) / max(ab @ ab, 1e-12), 0, 1); err = max(err, float(np.linalg.norm(a + s * ab - tg)))
        return sol.x, err


_LIGHT = {}


def _light_key(task):
    return (type(task).__name__, task.horizon, task.model.geom_pos.tobytes(), task.model.geom_size.tobytes())


def _light_build(task):
    import jax, jax.numpy as jp
    from mujodico.examples import methods
    import mujodico.examples.methods.ippas_lifted_multiple_shooting  # noqa: F401  (persistent XLA cache config)
    key = _light_key(task)
    if key not in _LIGHT:
        with jax.default_device(jax.devices('cpu')[0]):
            trans = methods.LiftedMultipleShootingTranscription(task, contact_smoothing=task.contact_smoothing * 0.01,
                                                                 sap_warmstart=False, far_field_margin=None, lookahead_ref=None)
        full = trans.true_step

        def f(x0_, us_, eps):
            def step(x, u):
                xn, cf = full(x, u, eps)
                return xn, (xn, cf)
            _, (xs_, cfs_) = jax.lax.scan(step, x0_, us_)
            return jp.concatenate([x0_[None], xs_]), cfs_
        _LIGHT[key] = (trans, jax.jit(f))
    return _LIGHT[key]


def sim_true_light(task, us, x0=None):
    """simtools.sim_true without building the IP-PAS solver (only the transcription whose true_step the judge uses; the
    same jitted scan as IppasLiftedMultipleShooting.rollout). Same law, same compiled program -> same states."""
    import jax, jax.numpy as jp
    trans, fn = _light_build(task)
    with jax.default_device(jax.devices('cpu')[0]):
        trans.update(task)
        x0 = task.x_0 if x0 is None else x0
        xs, _ = fn(jp.asarray(np.asarray(x0, np.float64)), jp.asarray(np.asarray(us, np.float64)), jp.asarray(trans.contact_smoothing * 0.0))
        return np.asarray(xs)
