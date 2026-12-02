"""A3 + A4 (HANDOFF_auto_geometry.md): object path and the 3D conditional-balance (SA-1) wrench LP, built from Scene + Kin.

Regions: the patches a slot can take and that are clear of the environment at the start (kin.clear_of_env) are clustered
into K regions by k-means on (position, NSCALE x normal); a region = centroid (relative to the object's centre of mass),
mean normal, extent (largest member distance). The SA-1 LP grows with (slots x regions)^2, hence regions, not raw patches.
Path (A3): the object rests until the lift step k_lift, then moves straight to the goal (orientation held: lift goals do not
constrain it; slerp otherwise). k_lift = the second-smallest per-slot earliest arrival (two slots are needed to hold it).
Reach: earliest step a slot core can sit on a region at Cartesian speed V (setting) from its start position.
Pair exclusions: slots (i, i2) on regions (j, j2) only if the needed core distance interval, widened by the region
extents, meets the slot pair's sampled distance range [Dmin, Dmax] (kin.Kin).
Supports: the resting set from Scene (one common support normal and the smallest friction; the lift tasks' supports lie on
one plane) while the object rests.
Gravity in the object frame at the start orientation (constant: lifts and yaw-only paths).

  python lp.py <TaskName[:seed]> [K]     -> HA3 report: which slots carry force on which regions at each step
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'geo')]
from scene import Scene, load_task, quat_mat
from kin import Kin, clear_of_env, slot_core

NSCALE = 0.02      # normal weight in the region clustering (m per unit normal)
V = 0.3            # Cartesian speed bound for reach times (m/s), one setting for all tasks
MARGIN = 0.3       # friction margin: mu / (1 + MARGIN)


def kmeans(X, K, it=50, seed=0):
    rng = np.random.default_rng(seed); C = X[rng.choice(len(X), min(K, len(X)), replace=False)]
    for _ in range(it):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        C2 = np.array([X[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(len(C))])
        if np.allclose(C2, C): break
        C = C2
    return lab


def regions(S, obj=0, K=12):
    o = S.objects[obj]; P = o['patches']; free = clear_of_env(S, obj)
    idx = np.nonzero(free)[0]; X = np.concatenate([P['p'][idx], NSCALE * P['n'][idx]], 1)
    lab = kmeans(X, K); R = []
    for k in sorted(set(lab.tolist())):
        mem = idx[lab == k]; c = P['p'][mem].mean(0); n = P['n'][mem].mean(0); n /= np.linalg.norm(n)
        from scene import tangents
        R.append(dict(c=c - o['com'], c_body=c, n=n, T=tangents(n), ext=float(np.linalg.norm(P['p'][mem] - c, axis=1).max()),
                      members=mem, slots=sorted({g for m_ in mem for g in P['slots'][m_]})))
    return R


def build(S, K_, N=15, Kreg=12, obj=0):
    m = S.m; d = S.d; o = S.objects[obj]; R = regions(S, obj, Kreg); slots = o['slots']; Sn = len(slots); Pn = len(R)
    T_tot = S.task.horizon * m.opt.timestep; dt_k = T_tot / N
    Rb = quat_mat(o['start'][3:]); pb = o['start'][:3]
    # reach (A3 timing): slot core at the start configuration -> region core point (straight line) at speed V
    core0 = {g: slot_core(m, d, g)[0].mean(0) for g in slots}; rad = {g: K_.radius[g] for g in slots}
    reach = np.zeros((Sn, Pn), int)
    for i, g in enumerate(slots):
        for j, r in enumerate(R):
            w = pb + Rb @ (r['c_body'] + rad[g] * r['n'])
            reach[i, j] = int(np.ceil(np.linalg.norm(w - core0[g]) / (V * dt_k))) if g in r['slots'] else N + 1
    first = np.sort(reach.min(1)); k_lift = int(min(first[1] if len(first) > 1 else first[0], N - 2))
    rest = [k < k_lift for k in range(N)]
    # pairwise exclusions from the sampled distance ranges
    # exact interval of needed core distances over the regions' member patches (region extents are too loose: a 20 mm pad
    # pair looked feasible across a 62 mm cube)
    Pp, Pnrm = o['patches']['p'], o['patches']['n']; excl = []
    for i in range(Sn):
        for i2 in range(i + 1, Sn):
            a, b = K_.idx[slots[i]], K_.idx[slots[i2]]; lo, hi = K_.Dmin[a, b] - 0.002, K_.Dmax[a, b] + 0.002
            for j in range(Pn):
                Ci = Pp[R[j]['members']] + rad[slots[i]] * Pnrm[R[j]['members']]
                for j2 in range(Pn):
                    Cj = Pp[R[j2]['members']] + rad[slots[i2]] * Pnrm[R[j2]['members']]
                    D = np.linalg.norm(Ci[:, None] - Cj[None], axis=-1)
                    if not ((D >= lo) & (D <= hi)).any(): excl.append(((i, j), (i2, j2)))
    mg = 9.81 * o['mass']; grav = Rb.T @ np.array([0, 0, -mg])
    mu = float(min(m.geom_friction[g][0] for g in o['geoms'])) / (1 + MARGIN)
    sup = None
    if o['supports']:
        ns = -np.mean([s['n_obj'] for s in o['supports']], 0); ns /= np.linalg.norm(ns)
        from scene import tangents
        sup = dict(n=ns, T=tangents(ns), mu=min(s['mu'] for s in o['supports']) / (1 + MARGIN), points=[s['p'] - o['com'] for s in o['supports']])
    patches = [dict(c=r['c'], n=r['n'], T=r['T']) for r in R]
    fcap = None
    if os.environ.get('LP_FCAP', '0') == '1':   # per-slot actuator-limited force capacity (median over kinematic samples), force_cap.py
        import force_cap; c_ = force_cap.slot_caps(S, K_, slots, 200); fcap = [c_[g][0] for g in slots]
    return dict(R=R, slots=slots, patches=patches, reach=reach, rest=rest, k_lift=k_lift, excl=excl, grav=grav, mu=mu, support=sup, N=N, mg=mg, fcap=fcap)


def _cap(B):
    """LP force cap per slot: 4 mg / mu (big-M), lowered to the slot's actuator-limited force capacity when LP_FCAP=1."""
    c = 4 * B['mg'] / B['mu']
    return c if B.get('fcap') is None else np.minimum(c, np.asarray(B['fcap'], float))


def solve(B, gamma=0.1):
    from wrench_lp import wrench_lp_sa1
    t = time.perf_counter()
    r = wrench_lp_sa1(B['patches'], [dict(start=None)] * len(B['slots']), B['rest'], B['grav'], B['mu'], B['N'],
                      f_ref=_cap(B), gamma=gamma, exclusions=B['excl'], support=B['support'], torque=True,
                      reach=B['reach'], fmax=_cap(B))
    r['wall'] = time.perf_counter() - t
    return r


def _stage(args):
    B, k = args
    from wrench_lp import wrench_lp_sa1
    reach = np.maximum(B['reach'] - k, 0)                 # stage LP at step k: reach bound becomes "available now or not"
    reach = np.where(B['reach'] > k, 1, 0)                # 1 = not reachable yet (k < reach), 0 = available
    r = wrench_lp_sa1(B['patches'], [dict(start=None)] * len(B['slots']), [B['rest'][k]], B['grav'], B['mu'], 1,
                      f_ref=_cap(B), gamma=0.0, exclusions=B['excl'], support=B['support'], torque=True,
                      reach=reach, fmax=_cap(B))
    return k, r


def solve_decomposed(B, workers=None):
    """per-step stage LPs (the only temporal coupling of the SA-1 LP is the switching penalty on the activities; temporal
    consistency is left to the Markov sampler), solved in parallel."""
    from multiprocessing import Pool
    t = time.perf_counter(); N = B['N']; Sn = len(B['slots']); Pn = len(B['R'])
    with Pool(workers or min(N, os.cpu_count() or 4)) as pool:
        res = dict(pool.map(_stage, [(B, k) for k in range(N)]))
    st = [res[k]['status'] for k in range(N)]
    out = dict(status='ok' if all(x == 'ok' for x in st) else str(st), wall=time.perf_counter() - t,
               nvar=sum(res[k].get('nvar', 0) for k in range(N)), stage_s=[res[k].get('s') for k in range(N)])
    if out['status'] == 'ok':
        out['a'] = np.concatenate([res[k]['a'] for k in range(N)]); out['fn'] = np.concatenate([res[k]['fn'] for k in range(N)])
        out['slack'] = np.array([float(np.sum(res[k]['slack'])) for k in range(N)])
    return out


def solve_decomposed_gpu(B, tol=1e-4, verbose=False):
    """stage LPs via the batched PDHG solver (gpu_lp.py): capture each stage's LP, check that the matrices / cost / rhs are
    shared, solve all stages as one batch, replay the solutions through the builder's own post-processing."""
    import gpu_lp as GL
    t0 = time.perf_counter(); N = B['N']
    calls = [(lambda k=k: _stage((B, k))[1]) for k in range(N)]
    caps = GL.capture(calls); t_build = time.perf_counter() - t0
    c, Aub, bub, Aeq, beq, _, _ = caps[0]
    same = all(np.array_equal(cp[0], c) and (cp[1] != Aub).nnz == 0 and (cp[3] != Aeq).nnz == 0 and np.array_equal(cp[2], bub)
               and np.array_equal(cp[4], beq) for cp in caps[1:])
    if not same: raise RuntimeError('stage LPs do not share matrices / cost / rhs')
    LB = np.stack([cp[5] for cp in caps]); UB = np.stack([cp[6] for cp in caps])
    X, info = GL.solve_stages(c, Aub, bub, Aeq, beq, LB, UB, tol=tol, verbose=verbose)
    t1 = time.perf_counter(); res = GL.replay(calls, list(X)); t_replay = time.perf_counter() - t1
    out = dict(status='ok', wall=time.perf_counter() - t0, t_build=t_build, t_solve=info['wall'], t_replay=t_replay, nvar=info['n'] * N,
               pdhg=info, a=np.concatenate([r['a'] for r in res]), fn=np.concatenate([r['fn'] for r in res]),
               slack=np.array([float(np.sum(r['slack'])) for r in res]), obj=np.array([float(np.dot(c, x)) for x in X]))
    return out


def joint_at_stage(B, k=None):
    """conditional (SA-1 world) activities at one stage: Y[i, j, i2, j2] = E[slot i on region j AND slot i2 on region j2],
    with a[i, j] on the diagonal blocks; solved with HiGHS on CPU (the held stage is the one the whole-grasp sampler uses)."""
    import sys as _sys, scipy.optimize as so
    k = B['N'] - 1 if k is None else k; grab = {}
    orig = so.linprog
    def cap(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, **kw):
        grab['V'] = dict(_sys._getframe(1).f_locals['V']); r = orig(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, **kw)
        grab['x'] = r.x; return r
    so.linprog = cap
    try: _stage((B, k))
    finally: so.linprog = orig
    V, x = grab['V'], grab['x']; Sn, Pn = len(B['slots']), len(B['R'])
    a = np.array([[x[V[('a', 0, i, j)]] for j in range(Pn)] for i in range(Sn)])
    Y = np.zeros((Sn, Pn, Sn, Pn))
    for i in range(Sn):
        for j in range(Pn):
            for i2 in range(Sn):
                for j2 in range(Pn):
                    key = ('Y', 0, (i, j), i2, j2)
                    if key in V: Y[i, j, i2, j2] = x[V[key]]
            Y[i, j, i, :] = 0.0; Y[i, j, i, j] = a[i, j]
    return a, Y


if __name__ == '__main__':
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    nm, _, sd = sys.argv[1].partition(':'); Kreg = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    S = Scene(load_task(nm, int(sd or 0))); K_ = Kin(S, 3000); B = build(S, K_, Kreg=Kreg); m = S.m
    print(f'===== {nm}: slots {len(B["slots"])}, regions {len(B["R"])}, exclusions {len(B["excl"])}, k_lift {B["k_lift"]}, mu {B["mu"]:.2f}')
    for j, r in enumerate(B['R']): print(f'  region {j:2d}: centre {np.round(1e3 * r["c_body"], 1)} mm  normal {np.round(r["n"], 2)}  extent {1e3 * r["ext"]:.1f} mm')
    mode = os.environ.get('LP_MODE', 'dec')
    r = solve_decomposed(B) if mode == 'dec' else (solve_decomposed_gpu(B, verbose=True) if mode == 'gpu' else solve(B))
    if mode == 'gpu': print(f"  build {r['t_build']:.1f} s  pdhg {r['t_solve']:.1f} s ({r['pdhg']['iters']} it, done {int(r['pdhg']['done'].sum())}/{len(r['pdhg']['done'])}, kkt max {r['pdhg']['kkt'].max():.1e})  replay {r['t_replay']:.1f} s")
    print(f'LP status {r["status"]}  vars {r.get("nvar")}  wall {r["wall"]:.1f} s  slack {np.sum(r["slack"]) if r["status"] == "ok" else None}')
    if r['status'] == 'ok':
        nm_ = lambda g: f'{m.geom(g).name or g}({m.body(m.geom_bodyid[g]).name})'
        for k in range(B['N']):
            act = [(nm_(B['slots'][i]), j, round(float(r['a'][k, i, j]), 2), round(float(r['fn'][k, i, j]), 2))
                   for i in range(len(B['slots'])) for j in range(len(B['R'])) if r['a'][k, i, j] > 0.05]
            print(f'  k {k:2d} {"rest" if B["rest"][k] else "move"}  slack {float(np.sum(r["slack"][k])):.3f}  ' + '  '.join(f'{a}->R{j} a{x} fn{f}' for a, j, x, f in act))
