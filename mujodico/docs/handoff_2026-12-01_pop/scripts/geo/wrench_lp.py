"""Plan B oracle (HANDOFF_geometry_scaling.md 2.4 B1 / B3): wrench-allocation LP on a patch list along a nominal object
path -> mode prior in the pop_mroot.py file format (X_round, U_round), so pop_round.py runs unchanged.

Geometry enters as numbers only: per patch a centre c, outward normal n, tangent basis T, tangent extents [lo, hi]
(object frame, already inflated by the slot radius). Slots = robot contact points with a start point (object frame)
and a column map patch -> model mode column. Nothing about which slot should touch which patch is written anywhere.

LP per step k = 0..N-1 (force of step k acts on the transition to knot k+1, as in the POP models):
  fn_ijk >= 0, ft_ijk (tangent dims), |ft| <= mu fn (pyramid), fn <= f_ref a_ijk, a in [0, 1], sum_j a_ijk <= 1,
  a_ijk = 0 for k < reach(i, j) (speed bound dmax along the shortest clear path from the slot start),
  pairwise exclusions a_ijk + a_i'j'k <= 1, support forces only while the nominal path rests on the support,
  balance  sum_ij (-fn n_j + T_j ft) [+ torque rows] + support + gravity + e_k = w_req,k.
  objective  rho_e |e|_1 + sum a + gamma sum |a_k+1 - a_k| + w_d sum dist_ij a_ijk.
f_ref (the activity scale) = |gravity| / mu by default (one slot carrying the whole weight on its cone edge).

The planar-pinch adapter (pinch_lift M1a) builds the patch list from the model's own face data and writes
<out>_s<seed>_round.npz with X_round (nominal object path, guessed pad path) and U_round (LP forces, prior mode columns).

  python wrench_lp.py --model pinch_lift --N 15 --seeds 0-19 --kw '{"dmax":0.03,"pad_dz":0.02}' --gamma 0.1 --out results/geo/lp_A
"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); PARENT = os.path.dirname(HERE)
TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
for p in (PARENT, HERE): sys.path.insert(0, p)
import numpy as np


# ------------------------------------------------------------------------------------------------ geometry helpers
def seg_clear(p, q, sdf, n=24, tol=1e-9):
    """segment p -> q stays outside the obstacle (sdf >= -tol at n+1 samples)."""
    for s in np.linspace(0, 1, n + 1):
        if sdf(p + s * (q - p)) < -tol: return False
    return True


def shortest_dists(start, targets, waypoints, sdf, ord=2):
    """Dijkstra on the visibility graph {start, waypoints, targets}; returns the path length to each target and the paths."""
    import heapq
    nodes = [np.asarray(start, float)] + [np.asarray(w, float) for w in waypoints] + [np.asarray(t, float) for t in targets]
    nw = len(waypoints); n = len(nodes)
    dist = np.full(n, np.inf); dist[0] = 0; prev = [-1] * n; done = np.zeros(n, bool); h = [(0., 0)]
    while h:
        d, v = heapq.heappop(h)
        if done[v]: continue
        done[v] = True
        if v > nw: continue                      # targets are sinks
        for w in range(1, n):
            if done[w] or w == v: continue
            if not seg_clear(nodes[v], nodes[w], sdf): continue
            nd = d + np.linalg.norm(nodes[w] - nodes[v], ord)
            if nd < dist[w]: dist[w] = nd; prev[w] = v; heapq.heappush(h, (nd, w))
    out = []; paths = []
    for t in range(1 + nw, n):
        out.append(dist[t]); pth = []; v = t
        while v >= 0: pth.append(nodes[v]); v = prev[v]
        paths.append(pth[::-1])
    return np.array(out), paths


# ------------------------------------------------------------------------------------------------ the LP (generic)
def wrench_lp(patches, slots, path_rest, grav, mu, N, dmax, f_ref=None, gamma=0.1, rho_e=100., w_d=0.0, exclusions=(),
              support=None, torque=False, fmax=4.0, reach=None, dist=None, forbid=None, wreq=None):
    """patches: list of dict(c, n, T (d x (d-1)), lo, hi). slots: list of dict(start). path_rest[k]: object rests on the
    support during step k (support forces allowed). grav: (d,) gravity force on the object. support: dict(n, T, mu, points)
    or None. reach[i, j]: earliest step slot i may touch patch j. exclusions: list of ((i, j), (i2, j2)).
    Returns dict(a (N, S, P), fn, ft, e, status, slack)."""
    from scipy.optimize import linprog
    d = len(grav); P = len(patches); S = len(slots); nt = d - 1
    f_ref = f_ref if f_ref is not None else np.linalg.norm(grav) / mu
    _fr = (lambda i_: float(np.asarray(f_ref).ravel()[i_])) if np.ndim(f_ref) else (lambda i_: f_ref)   # per-slot caps (LP_FCAP)
    _fm = (lambda i_: float(np.asarray(fmax).ravel()[i_])) if np.ndim(fmax) else (lambda i_: fmax)
    # variable layout per k: a[S,P], fn[S,P], ft[S,P,nt], s_sup (np_sup normal + np_sup*nt tangent), e+ (dw), e- (dw), dA[S,P]
    nsup = 0 if support is None else len(support['points'])
    dw = d + (3 if (torque and d == 3) else (1 if (torque and d == 2) else 0))
    off = {}; n = 0
    def blk(name, size):
        nonlocal n; off[name] = n; n += size
    for k in range(N):
        blk(('a', k), S * P); blk(('fn', k), S * P); blk(('ft', k), S * P * nt); blk(('sn', k), nsup); blk(('st', k), nsup * nt)
        blk(('ep', k), dw); blk(('em', k), dw); blk(('da', k), S * P)
    c = np.zeros(n); lb = np.zeros(n); ub = np.full(n, np.inf)
    U_r = []; U_b = []; E_r = []; E_b = []
    def ia(k, i, j): return off[('a', k)] + i * P + j
    def ifn(k, i, j): return off[('fn', k)] + i * P + j
    def ift(k, i, j, t): return off[('ft', k)] + (i * P + j) * nt + t
    for k in range(N):
        for i in range(S):
            for j in range(P):
                ub[ia(k, i, j)] = 1.0; ub[ifn(k, i, j)] = _fm(i)
                for t in range(nt): lb[ift(k, i, j, t)] = -np.inf
                if (reach is not None and k < reach[i, j]) or (forbid is not None and forbid[k, i, j]):
                    ub[ia(k, i, j)] = 0.0; ub[ifn(k, i, j)] = 0.0
                c[ia(k, i, j)] = 1.0 + (w_d * dist[i, j] if (dist is not None and w_d > 0 and np.isfinite(dist[i, j])) else 0.0)
                # pyramid: +-ft_t - mu' fn <= 0 with mu' = mu / sqrt(nt) for nt > 1 (inner pyramid)
                mup = mu / np.sqrt(nt) if nt > 1 else mu
                for t in range(nt):
                    for sg in (1, -1): U_r.append({ift(k, i, j, t): sg, ifn(k, i, j): -mup}); U_b.append(0.)
                U_r.append({ifn(k, i, j): 1., ia(k, i, j): -_fr(i)}); U_b.append(0.)
            U_r.append({ia(k, i, j): 1. for j in range(P)}); U_b.append(1.)
        for (i, j), (i2, j2) in exclusions:
            U_r.append({ia(k, i, j): 1., ia(k, i2, j2): 1.}); U_b.append(1.)
        # support
        for m in range(nsup):
            sn = off[('sn', k)] + m
            if not path_rest[k]: ub[sn] = 0.
            mus = support['mu'] / np.sqrt(nt) if nt > 1 else support['mu']
            for t in range(nt):
                st = off[('st', k)] + m * nt + t; lb[st] = -np.inf
                for sg in (1, -1): U_r.append({st: sg, sn: -mus}); U_b.append(0.)
        # slack
        for q in range(dw): c[off[('ep', k)] + q] = rho_e; c[off[('em', k)] + q] = rho_e
        # switching |a_k+1 - a_k| <= da_k
        if k + 1 < N:
            for i in range(S):
                for j in range(P):
                    v = off[('da', k)] + i * P + j; c[v] = gamma
                    U_r.append({ia(k + 1, i, j): 1., ia(k, i, j): -1., v: -1.}); U_b.append(0.)
                    U_r.append({ia(k + 1, i, j): -1., ia(k, i, j): 1., v: -1.}); U_b.append(0.)
        else:
            ub[off[('da', k)]:off[('da', k)] + S * P] = 0.
        # balance rows
        for q in range(dw):
            row = {}
            for i in range(S):
                for j, pj in enumerate(patches):
                    nn = np.asarray(pj['n'], float); TT = np.asarray(pj['T'], float).reshape(d, nt); cc = np.asarray(pj['c'], float)
                    if q < d:
                        if abs(nn[q]) > 0: row[ifn(k, i, j)] = -nn[q]
                        for t in range(nt):
                            if abs(TT[q, t]) > 0: row[ift(k, i, j, t)] = TT[q, t]
                    else:                                  # torque about the object origin: c x f
                        def cross_coef(vec):
                            if d == 2: return cc[0] * vec[1] - cc[1] * vec[0]
                            return np.cross(cc, vec)[q - d]
                        v = cross_coef(-nn)
                        if abs(v) > 0: row[ifn(k, i, j)] = v
                        for t in range(nt):
                            v = cross_coef(TT[:, t])
                            if abs(v) > 0: row[ift(k, i, j, t)] = v
            for m in range(nsup):
                sn = off[('sn', k)] + m; sp = np.asarray(support['points'][m], float)
                nn = np.asarray(support['n'], float); TT = np.asarray(support['T'], float).reshape(d, nt)
                if q < d:
                    if abs(nn[q]) > 0: row[sn] = nn[q]
                    for t in range(nt):
                        if abs(TT[q, t]) > 0: row[off[('st', k)] + m * nt + t] = TT[q, t]
                else:
                    def cross_coef(vec):
                        if d == 2: return sp[0] * vec[1] - sp[1] * vec[0]
                        return np.cross(sp, vec)[q - d]
                    v = cross_coef(nn)
                    if abs(v) > 0: row[sn] = v
                    for t in range(nt):
                        v = cross_coef(TT[:, t])
                        if abs(v) > 0: row[off[('st', k)] + m * nt + t] = v
            row[off[('ep', k)] + q] = 1.; row[off[('em', k)] + q] = -1.
            E_r.append(row); E_b.append(-((grav[q] if q < d else 0.0) - (0.0 if wreq is None else float(wreq[q]))))
    from scipy.sparse import csr_matrix
    def mat(R):
        ii, jj, vv = [], [], []
        for r, row in enumerate(R):
            for j, v in row.items(): ii.append(r); jj.append(j); vv.append(v)
        return csr_matrix((vv, (ii, jj)), shape=(len(R), n))
    t0 = time.perf_counter()
    r = linprog(c, A_ub=mat(U_r), b_ub=np.array(U_b), A_eq=mat(E_r), b_eq=np.array(E_b), bounds=np.c_[lb, ub], method='highs')
    ts = time.perf_counter() - t0
    if r.status != 0: return dict(status=f'lp {r.status} {r.message}', s=ts)
    z = r.x
    a = np.stack([z[off[('a', k)]:off[('a', k)] + S * P].reshape(S, P) for k in range(N)])
    fn = np.stack([z[off[('fn', k)]:off[('fn', k)] + S * P].reshape(S, P) for k in range(N)])
    ft = np.stack([z[off[('ft', k)]:off[('ft', k)] + S * P * nt].reshape(S, P, nt) for k in range(N)])
    e = np.stack([z[off[('ep', k)]:off[('ep', k)] + dw] - z[off[('em', k)]:off[('em', k)] + dw] for k in range(N)])
    return dict(status='ok', a=a, fn=fn, ft=ft, e=e, slack=np.abs(e).sum(1), obj=float(r.fun), s=ts, nvar=n,
                ncon=len(U_r) + len(E_r))


def wrench_lp_sa1(patches, slots, path_rest, grav, mu, N, dmax=None, f_ref=None, gamma=0.1, rho_e=100., w_d=0.0, exclusions=(),
                  support=None, torque=False, fmax=4.0, reach=None, dist=None, forbid=None, symmetric=True, wreq=None):
    """Conditional-balance LP (Sherali-Adams level 1 on the slot -> patch disjunction): the LP analogue of the order-2
    moment relaxation's localizing products (balance row x mode indicator).
    Worlds per slot i: 'i on patch j' (mass a_ij) and 'i free' (mass a_i0 = 1 - sum_j a_ij). In each world w the forces
    are conditional (perspective) copies F^w = E[f 1_w], Y^w = E[a 1_w]; the world's own slot is fixed to its patch
    (or to no force), every world balances the object (gravity scaled by the world's mass), and the copies of each
    slot's worlds sum to the unconditional forces. Exclusions and reach bounds hold in every world."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    d = len(grav); P = len(patches); S = len(slots); nt = d - 1
    f_ref = f_ref if f_ref is not None else np.linalg.norm(grav) / mu
    _fr = (lambda i_: float(np.asarray(f_ref).ravel()[i_])) if np.ndim(f_ref) else (lambda i_: f_ref)   # per-slot caps (LP_FCAP)
    _fm = (lambda i_: float(np.asarray(fmax).ravel()[i_])) if np.ndim(fmax) else (lambda i_: fmax)
    nsup = 0 if support is None else len(support['points'])
    dw = d + (3 if (torque and d == 3) else (1 if (torque and d == 2) else 0))
    mup = mu / np.sqrt(nt) if nt > 1 else mu
    V = {}; lb = []; ub = []; c = []
    def var(key, lo=0., hi=np.inf, cost=0.):
        V[key] = len(lb); lb.append(lo); ub.append(hi); c.append(cost); return V[key]
    R_ub = []; B_ub = []; R_eq = []; B_eq = []
    W = [(i, j) for i in range(S) for j in list(range(P)) + [-1]]       # -1 = free world
    def allowed(k, i, j):
        if reach is not None and k < reach[i, j]: return False
        if forbid is not None and forbid[k, i, j]: return False
        return True
    for k in range(N):
        for i in range(S):
            for j in range(P):
                ok = allowed(k, i, j)
                var(('a', k, i, j), 0., 1. if ok else 0., 1.0 + (w_d * dist[i, j] if (dist is not None and w_d > 0 and np.isfinite(dist[i, j])) else 0.))
            var(('a', k, i, -1), 0., 1.)
            R_eq.append({V[('a', k, i, j)]: 1. for j in list(range(P)) + [-1]}); B_eq.append(1.)
        for (i, j), (i2, j2) in exclusions:
            R_ub.append({V[('a', k, i, j)]: 1., V[('a', k, i2, j2)]: 1.}); B_ub.append(1.)
        if k + 1 < N:
            pass
        for w in W:
            wi, wj = w; aw = V[('a', k, wi, wj)]
            for i in range(S):
                for j in range(P):
                    ok = allowed(k, i, j)
                    if i == wi:
                        y = var(('Y', k, w, i, j), 0., 0.)          # fixed below by an equality (own slot)
                        if j == wj: R_eq.append({y: 1., aw: -1.}); B_eq.append(0.); ub[y] = np.inf
                    else:
                        y = var(('Y', k, w, i, j), 0., np.inf if ok else 0.)
                        R_ub.append({y: 1., aw: -1.}); B_ub.append(0.)                       # Y <= a_w
                        R_ub.append({y: 1., V[('a', k, i, j)]: -1.}); B_ub.append(0.)        # Y <= a_ij
                        R_ub.append({y: -1., aw: 1., V[('a', k, i, j)]: 1.}); B_ub.append(1.)  # Y >= a_w + a_ij - 1
                    fn = var(('Fn', k, w, i, j), 0., np.inf)
                    R_ub.append({fn: 1., y: -_fr(i)}); B_ub.append(0.)
                    R_ub.append({fn: 1., aw: -_fm(i)}); B_ub.append(0.)
                    for t in range(nt):
                        ft = var(('Ft', k, w, i, j, t), -np.inf, np.inf)
                        for sg in (1, -1): R_ub.append({ft: sg, fn: -mup}); B_ub.append(0.)
                if i != wi:
                    R_ub.append({**{V[('Y', k, w, i, j)]: 1. for j in range(P)}, aw: -1.}); B_ub.append(0.)
            for (i, j), (i2, j2) in exclusions:
                R_ub.append({V[('Y', k, w, i, j)]: 1., V[('Y', k, w, i2, j2)]: 1., aw: -1.}); B_ub.append(0.)
            for m in range(nsup):
                sn = var(('Sn', k, w, m), 0., np.inf if path_rest[k] else 0.)
                mus = support['mu'] / np.sqrt(nt) if nt > 1 else support['mu']
                for t in range(nt):
                    st = var(('St', k, w, m, t), -np.inf, np.inf)
                    for sg in (1, -1): R_ub.append({st: sg, sn: -mus}); B_ub.append(0.)
            for q in range(dw):
                ep = var(('ep', k, w, q), 0., np.inf, rho_e); em = var(('em', k, w, q), 0., np.inf, rho_e)
                row = {ep: 1., em: -1.}
                for i in range(S):
                    for j, pj in enumerate(patches):
                        nn = np.asarray(pj['n'], float); TT = np.asarray(pj['T'], float).reshape(d, nt); cc = np.asarray(pj['c'], float)
                        def cc_(vec, cc=cc):
                            if q < d: return vec[q]
                            if d == 2: return cc[0] * vec[1] - cc[1] * vec[0]
                            return np.cross(cc, vec)[q - d]
                        v = cc_(-nn)
                        if abs(v) > 0: row[V[('Fn', k, w, i, j)]] = row.get(V[('Fn', k, w, i, j)], 0) + v
                        for t in range(nt):
                            v = cc_(TT[:, t])
                            if abs(v) > 0: row[V[('Ft', k, w, i, j, t)]] = row.get(V[('Ft', k, w, i, j, t)], 0) + v
                for m in range(nsup):
                    sp = np.asarray(support['points'][m], float); nn = np.asarray(support['n'], float)
                    TT = np.asarray(support['T'], float).reshape(d, nt)
                    def cs_(vec):
                        if q < d: return vec[q]
                        if d == 2: return sp[0] * vec[1] - sp[1] * vec[0]
                        return np.cross(sp, vec)[q - d]
                    v = cs_(nn)
                    if abs(v) > 0: row[V[('Sn', k, w, m)]] = v
                    for t in range(nt):
                        v = cs_(TT[:, t])
                        if abs(v) > 0: row[V[('St', k, w, m, t)]] = v
                gq = (grav[q] if q < d else 0.0) - (0.0 if wreq is None else float(np.asarray(wreq)[min(k, len(wreq) - 1)][q]) if np.ndim(wreq) == 2 else (0.0 if wreq is None else float(wreq[q])))
                if abs(gq) > 0: row[aw] = row.get(aw, 0) + gq
                R_eq.append(row); B_eq.append(0.)
        # consistency: for every slot i, its worlds partition the space -> sum_w over i's worlds of copies = unconditional
        for i in range(S):
            for i2 in range(S):
                for j2 in range(P):
                    keys = [w for w in W if w[0] == i]
                    if i2 != i:
                        R_eq.append({**{V[('Y', k, w, i2, j2)]: 1. for w in keys}, V[('a', k, i2, j2)]: -1.}); B_eq.append(0.)
                    # forces: all slots' worlds must agree on the unconditional force -> compare with slot 0's worlds
                    if i > 0:
                        ref = [w for w in W if w[0] == 0]
                        row = {}
                        for w in keys: row[V[('Fn', k, w, i2, j2)]] = row.get(V[('Fn', k, w, i2, j2)], 0) + 1.
                        for w in ref: row[V[('Fn', k, w, i2, j2)]] = row.get(V[('Fn', k, w, i2, j2)], 0) - 1.
                        R_eq.append(row); B_eq.append(0.)
                        for t in range(nt):
                            row = {}
                            for w in keys: row[V[('Ft', k, w, i2, j2, t)]] = row.get(V[('Ft', k, w, i2, j2, t)], 0) + 1.
                            for w in ref: row[V[('Ft', k, w, i2, j2, t)]] = row.get(V[('Ft', k, w, i2, j2, t)], 0) - 1.
                            R_eq.append(row); B_eq.append(0.)
        if symmetric:
            for i in range(S):
                for j in range(P):
                    for i2 in range(i + 1, S):
                        for j2 in list(range(P)) + [-1]:
                            if j2 == -1: continue
                            R_eq.append({V[('Y', k, (i, j), i2, j2)]: 1., V[('Y', k, (i2, j2), i, j)]: -1.}); B_eq.append(0.)
    # switching on the unconditional activities
    for k in range(N - 1):
        for i in range(S):
            for j in range(P):
                v = var(('da', k, i, j), 0., np.inf, gamma)
                R_ub.append({V[('a', k + 1, i, j)]: 1., V[('a', k, i, j)]: -1., v: -1.}); B_ub.append(0.)
                R_ub.append({V[('a', k + 1, i, j)]: -1., V[('a', k, i, j)]: 1., v: -1.}); B_ub.append(0.)
    n = len(lb)
    def mat(R):
        ii, jj, vv = [], [], []
        for r_, row in enumerate(R):
            for j_, v in row.items(): ii.append(r_); jj.append(j_); vv.append(v)
        return csr_matrix((vv, (ii, jj)), shape=(len(R), n))
    t0 = time.perf_counter()
    r = linprog(np.array(c), A_ub=mat(R_ub), b_ub=np.array(B_ub), A_eq=mat(R_eq), b_eq=np.array(B_eq), bounds=np.c_[lb, ub], method='highs')
    ts = time.perf_counter() - t0
    if r.status != 0: return dict(status=f'lp {r.status} {r.message}', s=ts)
    z = r.x
    a = np.array([[[z[V[('a', k, i, j)]] for j in range(P)] for i in range(S)] for k in range(N)])
    # unconditional forces = sum over slot 0's worlds of the copies
    ref = [w for w in W if w[0] == 0]
    fn = np.array([[[sum(z[V[('Fn', k, w, i, j)]] for w in ref) for j in range(P)] for i in range(S)] for k in range(N)])
    ft = np.array([[[[sum(z[V[('Ft', k, w, i, j, t)]] for w in ref) for t in range(nt)] for j in range(P)] for i in range(S)] for k in range(N)])
    e = np.array([sum(abs(z[V[('ep', k, w, q)]] - z[V[('em', k, w, q)]]) for w in W for q in range(dw)) for k in range(N)])
    return dict(status='ok', a=a, fn=fn, ft=ft, e=e, slack=e, obj=float(r.fun), s=ts, nvar=n, ncon=len(R_ub) + len(R_eq))


def mode_fixed_lp(patches, slots, path_rest, grav, mu, N, assign, **kw):
    """B3: LP with the activity pattern fixed by a slot -> patch assignment (assign[k, i] = patch index, -1 = free).
    Returns the wrench_lp result; result['slack'].sum() ~ 0 means the sequence can carry the required wrench."""
    P = len(patches); S = len(slots); forbid = np.ones((N, S, P), bool)
    for k in range(N):
        for i in range(S):
            if assign[k, i] >= 0: forbid[k, i, assign[k, i]] = False
    return wrench_lp(patches, slots, path_rest, grav, mu, N, forbid=forbid, **kw)


# ------------------------------------------------------------------------------------------------ planar pinch adapter
def pinch_patches(o):
    """M1a faces (object frame (y, z) relative to the cube centre, inflated by the pad radius) as patches; mode column
    j of each pad's group is contact with patch j (pinch_lift: 0 +y, 1 -y, 2 top). Side faces honour pad_dz."""
    import pop_models as PM
    Ks = o.meta['knot_sets']; out = []
    for j in range(o.meta.get('n_contact', 3)):
        Ae, be, Au, bu = Ks[j]; n = np.asarray(Ae[0], float); Hc = float(be[0]); t = np.asarray(Au[0], float)
        hi = float(bu[0]); lo = -float(bu[1])
        out.append(dict(name=o.meta['modes'][j], c=n * Hc + t * 0.5 * (lo + hi), n=n, T=t.reshape(2, 1), lo=lo, hi=hi,
                        half=0.5 * (hi - lo), t=t))
    return out


def pinch_sdf(o, patches=None):
    """signed distance (max of the contact patches' half-spaces) of a pad point to the inflated object, open toward the
    table (downward-facing patches are not in the list), and the polygon corners as waypoints (convex objects)."""
    patches = patches or pinch_patches(o)
    N_ = np.array([p['n'] for p in patches]); O_ = np.array([p['c'] @ p['n'] for p in patches])
    zf = o.meta.get('zfloor')
    if zf is None:
        from pop_models import ZW_MIN, PAD_D
        zf = ZW_MIN - PAD_D - float(o.meta.get('h_rest', o.x0[1]))
    def sdf_obj(p): return float(np.max(N_ @ np.asarray(p) - O_))
    def sdf(p): return min(sdf_obj(p), float(np.asarray(p)[1] - zf))    # obstacle = object OR below the pad floor
    order = np.argsort([np.arctan2(n[1], n[0]) for n in N_]); corners = []
    for a_, b_ in zip(order[:-1], order[1:]):          # consecutive normals by angle -> line intersections
        A = np.array([N_[a_], N_[b_]])
        if abs(np.linalg.det(A)) < 1e-9: continue
        v = np.linalg.solve(A, [O_[a_], O_[b_]])
        if sdf_obj(v) < 1e-9 and v[1] >= zf - 1e-9: corners.append(v * 1.0001 + 1e-6 * (N_[a_] + N_[b_]))
    for n_, o_ in zip(N_, O_):                         # where each patch line meets the floor: waypoints around the base
        if abs(n_[0]) > 1e-6:
            v = np.array([(o_ - n_[1] * zf) / n_[0], zf])
            if sdf_obj(v) > -1e-9 and sdf_obj(v) < 1e-6: corners.append(v + np.array([np.sign(n_[0]) * 1e-6, 1e-6]))
    return sdf, corners


def jaw_exclusions(patches, thr=0.3):
    """slot 0 is the +y jaw, slot 1 the -y jaw (a kinematic fact of the parallel gripper): slot 0 on a patch facing -y
    excludes slot 1 on a patch facing +y at the same step."""
    neg = [j for j, p in enumerate(patches) if p['n'][0] < -thr]; pos = [j for j, p in enumerate(patches) if p['n'][0] > thr]
    return [((0, a), (1, b)) for a in neg for b in pos]


def pinch_pair_exclusions(o):
    """robot coupling of the parallel gripper as a pairwise table (section 5: 'exclusion table from the kinematics'):
    pad L on patch a and pad R on patch b at the same step are compatible iff some pad points exist with rL in a's knot
    set, rR in b's, equal height (one wrist) and opening yL - yR in [2 r_pad, 2 r_pad + 2 stroke]. LP feasibility per pair."""
    from scipy.optimize import linprog
    from pop_models import R_PAD, STROKE
    K = o.meta['knot_sets']; P = o.meta.get('n_contact', 3); out = []
    for a_ in range(P):
        for b_ in range(P):
            Ae, be, Au, bu = [], [], [], []
            for off, (ae, bE, au, bU) in ((0, K[a_]), (2, K[b_])):
                for row, v in zip(ae, bE): r = [0.0] * 4; r[off:off + 2] = row; Ae.append(r); be.append(v)
                for row, v in zip(au, bU): r = [0.0] * 4; r[off:off + 2] = row; Au.append(r); bu.append(v)
            Ae.append([0, 1, 0, -1]); be.append(0.0)                                  # same height
            Au.append([-1, 0, 1, 0]); bu.append(-2 * R_PAD)                           # yL - yR >= 2 r
            Au.append([1, 0, -1, 0]); bu.append(2 * R_PAD + 2 * STROKE)               # yL - yR <= 2 r + 2 stroke
            r = linprog(np.zeros(4), A_ub=np.array(Au), b_ub=np.array(bu), A_eq=np.array(Ae), b_eq=np.array(be), bounds=[(-1, 1)] * 4)
            if r.status != 0: out.append(((0, a_), (1, b_)))
    return out


def nominal_path(o, kind='straight', t0=0):
    """object path (N+1, 2) in the pinch plane: straight interpolation start -> goal over all N steps (D-path default),
    or 'delayed': rest for t0 steps, then straight."""
    N = o.N; m = o.meta; p0 = np.array([m['cy0'], o.x0[1]]); pg = np.array([m['cy0'], m['zg']])
    s = np.clip((np.arange(N + 1) - t0) / max(N - t0, 1), 0, 1) if kind == 'delayed' else np.arange(N + 1) / N
    return p0[None] + s[:, None] * (pg - p0)[None]


def pinch_oracle(o, gamma=0.1, kind='straight', t0=0, exclusion=True, w_d=0.0, f_ref=None, rho_e=100.,
                 free_split='path', act_floor=0.0, lp='plain', metric='inf', mix=0.0, mix_reach=True):
    """Builds the LP for a pinch model instance, solves it and returns (X_round, U_round, info)."""
    N = o.N; m = o.meta; dmax = float(o.meta.get('dmax', 0.03))
    pts = [np.asarray(p, float) for p in m['pad_points'](np.asarray(o.x0, float))]
    patches = pinch_patches(o); P = len(patches); S = len(pts)
    sdf, corners = pinch_sdf(o, patches)
    reach = np.zeros((S, P), int); dist = np.zeros((S, P)); paths = {}
    for i, p in enumerate(pts):
        tg = []
        for pj in patches:   # nearest point of the patch segment: sample 5 points
            tg.append([pj['c'] + pj['t'] * s for s in np.linspace(-pj['half'], pj['half'], 5)])
        flat = [q for g in tg for q in g]
        D, PTH = shortest_dists(p, flat, corners, sdf, ord=np.inf if metric == 'inf' else 2)
        for j in range(P):
            jj = int(np.argmin(D[5 * j:5 * j + 5])); dist[i, j] = D[5 * j + jj]; paths[(i, j)] = PTH[5 * j + jj]
            reach[i, j] = int(np.ceil(dist[i, j] / dmax - 1e-9)) if np.isfinite(dist[i, j]) else N + 1   # unreachable: never
    path = nominal_path(o, kind, t0)
    rest = [abs(path[k + 1, 1] - o.x0[1]) < 1e-9 for k in range(N)]
    grav = np.array([0.0, -m['mg']])
    # jaws cannot swap sides: L (+y jaw) on the -y face excludes R (-y jaw) on the +y face; same face for both is allowed
    # by the LP but cannot balance a lift anyway
    excl = (sorted(set(jaw_exclusions(patches)) | set(pinch_pair_exclusions(o))) if o.nx == 5 else jaw_exclusions(patches)) if exclusion else []   # nx 8 = Allegro (separate tip heights)
    info_excl = len(excl)
    sup = dict(n=np.array([0., 1.]), T=np.array([[1.], [0.]]), mu=float(o.meta.get('mu_support', 0.7)), points=[np.array([0., -o.x0[1]])])
    fn_ = wrench_lp_sa1 if lp == 'sa1' else wrench_lp
    r = fn_(patches, [dict(start=p) for p in pts], rest, grav, m['mu'], N, dmax, f_ref=f_ref, gamma=gamma, rho_e=rho_e,
                  w_d=w_d, exclusions=excl, support=sup, reach=reach, dist=dist, fmax=4.0)
    info = dict(lp=lp, n_excl=info_excl, status=r['status'], lp_s=r['s'], reach=reach.tolist(), dist=dist.round(4).tolist(), kind=kind, t0=t0)
    if r['status'] != 'ok': return None, None, info
    a = r['a']; info.update(slack=float(r['slack'].sum()), slack_steps=int((r['slack'] > 1e-6).sum()), nvar=r['nvar'],
                            ncon=r['ncon'], obj=r['obj'])
    X, U = pinch_round_arrays(o, patches, pts, paths, path, r, free_split=free_split, act_floor=act_floor)
    if mix > 0:   # prior smoothing: mix with the uniform distribution over the modes still ADMISSIBLE at that step
        # (contact with patch j is impossible before reach[i, j]: a hard necessary condition, kept at zero)
        for i, (_, ix) in enumerate(o.meta['groups']):
            col = np.clip(U[:, ix], 0, None); col = col / np.maximum(col.sum(1, keepdims=True), 1e-12)
            adm = np.ones_like(col)
            for k in range(N):
                for j in range(P): adm[k, j] = 1.0 if (k >= reach[i, j] or not mix_reach) else 0.0
            uni = adm / adm.sum(1, keepdims=True)
            U[:, ix] = (1 - mix) * col + mix * uni
    info.update(metric=metric, mix=mix, mix_reach=mix_reach)
    return X, U, info


def pinch_round_arrays(o, patches, pts, paths, path, r, free_split='path', act_floor=0.0):
    """X_round: nominal cube path + guessed pad path (slot travels its shortest clear path at dmax to the first patch it
    is active on, then stays on the patch, object-relative); U_round: LP forces + prior mode columns (contact j = a_ij,
    free mass 1 - sum_j a split over the free cells that contain the guessed pad point at knots k and k+1)."""
    N = o.N; m = o.meta; dmax = float(m.get('dmax', 0.03)); a = r['a']; S = len(pts); P = len(patches)
    Ks = m['knot_sets']; M = len(Ks)
    rel = np.zeros((N + 1, S, 2))
    for i in range(S):
        act = a[:, i, :].sum(1) > 1e-6
        if not act.any(): rel[:, i] = pts[i]; continue
        k1 = int(np.argmax(act)); j = int(a[k1, i].argmax())
        pth = paths[(i, j)]; seg = np.r_[0, np.cumsum([np.linalg.norm(pth[q + 1] - pth[q]) for q in range(len(pth) - 1)])]
        L = seg[-1]
        for k in range(N + 1):
            if k >= k1: s = L
            else: s = min(L, L * k / max(k1, 1))   # uniform speed, arrives at knot k1
            q = np.searchsorted(seg, s, side='right') - 1; q = min(q, len(pth) - 2)
            w = 0 if seg[q + 1] - seg[q] < 1e-12 else (s - seg[q]) / (seg[q + 1] - seg[q])
            rel[k, i] = pth[q] + w * (pth[q + 1] - pth[q])
        # while active on a patch, sit at that patch's chosen point; after the last contact, stay
        for k in range(N):
            if a[k, i].sum() > 1e-6:
                jj = int(a[k, i].argmax()); rel[k, i] = rel[k + 1, i] = pth[-1] if jj == j else patches[jj]['c']
    X = np.zeros((N + 1, o.nx)); X[:, 0] = path[:, 0]; X[:, 1] = path[:, 1]
    if o.nx == 8:   # Allegro layout (cy, cz, yF, zF, yT, zT, yw, zw): tips own (y, z); wrist follows the tips' mean shift
        x0 = np.asarray(o.x0, float)
        for i, c in enumerate((2, 4)): X[:, c] = path[:, 0] + rel[:, i, 0]; X[:, c + 1] = path[:, 1] + rel[:, i, 1]
        sh = 0.5 * ((X[:, 2] - x0[2]) + (X[:, 4] - x0[4])), 0.5 * ((X[:, 3] - x0[3]) + (X[:, 5] - x0[5]))
        X[:, 6] = x0[6] + sh[0]; X[:, 7] = x0[7] + sh[1]; X[0] = x0
    else:
        X[:, 2] = path[:, 0] + rel[:, 0, 0]; X[:, 3] = path[:, 0] + rel[:, 1, 0]
        from pop_models import PAD_D
        X[:, 4] = np.maximum(0.5 * (rel[:, 0, 1] + rel[:, 1, 1]) + path[:, 1] + PAD_D, m.get('zw_min', 0.051)); X[0] = o.x0
    U = np.zeros((N, o.nu))
    groups = [ix for _, ix in m['groups']]
    for k in range(N):
        for i in range(S):
            f = np.zeros(2)
            for j, pj in enumerate(patches): f += -r['fn'][k, i, j] * pj['n'] + pj['T'][:, 0] * r['ft'][k, i, j, 0]
            U[k, 2 * i:2 * i + 2] = f
            col = np.zeros(M); act = np.clip(a[k, i], 0, 1)
            col[:P] = np.maximum(act, act_floor * 0)   # contact modes
            free = max(0.0, 1.0 - act.sum())
            cells = list(range(P, M))
            if free_split == 'path':
                adm = []
                for c_ in cells:
                    Ae, be, Au, bu = Ks[c_]
                    ok = all(np.dot(row, rel[kk, i]) <= b + 1e-9 for kk in (k, k + 1) for row, b in zip(Au, bu))
                    if ok: adm.append(c_)
                cells = adm or cells
            for c_ in cells: col[c_] = free / len(cells)
            U[k, groups[i]] = col
    return X, U


def seeds_of(s):
    out = []
    for p in s.split(','):
        if '-' in p: a_, b_ = p.split('-'); out += list(range(int(a_), int(b_) + 1))
        else: out.append(int(p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='pinch_lift'); ap.add_argument('--N', type=int, default=15); ap.add_argument('--seeds', required=True)
    ap.add_argument('--kw', default='{}'); ap.add_argument('--gamma', type=float, default=0.1); ap.add_argument('--path', default='straight')
    ap.add_argument('--t0', type=int, default=0); ap.add_argument('--no-excl', action='store_true'); ap.add_argument('--w-d', type=float, default=0.0)
    ap.add_argument('--f-ref', type=float, default=0.0); ap.add_argument('--free-split', default='path'); ap.add_argument('--lp', default='plain', choices=['plain', 'sa1']); ap.add_argument('--metric', default='inf'); ap.add_argument('--mix', type=float, default=0.0); ap.add_argument('--out', required=True)
    a = ap.parse_args(); kw = json.loads(a.kw)
    from pop_root import get_model
    import pop_gen  # noqa: F401  (registers gen_pinch and the geo model wrappers)
    for s in seeds_of(a.seeds):
        t = time.perf_counter(); o = get_model(a.model, a.N, s, dict(kw)); o.meta.setdefault('dmax', kw.get('dmax', 0.05))
        if o.nx == 8:   # Allegro planar model: bar starts at y = 0; tip floor = tip radius above the table
            import pop_models as PM
            A_ = dict(PM.ALG, **PM.ALG_OBJ[o.meta.get('obj', kw.get('obj', 'bar'))]); o.meta.setdefault('cy0', 0.0)
            o.meta.setdefault('zfloor', A_['r_tip'] - float(o.x0[1])); o.meta['dmax'] = kw.get('dmax', 0.03)
            o.meta['mu_support'] = 0.0 if A_.get('support') == 'roll' else A_['mu_table']   # rolling support: no sideways force
        X, U, info = pinch_oracle(o, gamma=a.gamma, kind=a.path, t0=a.t0, exclusion=not a.no_excl, w_d=a.w_d,
                                  f_ref=a.f_ref or None, free_split=a.free_split, lp=a.lp, metric=a.metric, mix=a.mix)
        info.update(seed=s, model=a.model, N=a.N, kw=kw, gamma=a.gamma, wall=time.perf_counter() - t)
        if X is not None:
            np.savez_compressed(f'{a.out}_s{s}_round.npz', X_round=X, U_round=U)
            import pop_round as PR
            Pm = PR.probs(o, U); info['prior_argmax'] = [''.join(map(str, Pm[:, g].argmax(1))) for g in range(Pm.shape[1])]
        with open(a.out + '.jsonl', 'a') as fh: fh.write(json.dumps(info, default=float) + '\n')
        print('ROW', json.dumps({k: v for k, v in info.items() if k not in ('dist',)}, default=float), flush=True)


if __name__ == '__main__': main()
