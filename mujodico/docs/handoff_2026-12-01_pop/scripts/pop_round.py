"""RND + MFX: sampled mode rounding of an R2P model (contact_modes.py generalized to mode groups).

Modes come from o.meta['groups'] (one one-hot block per robot contact point). A candidate is a (N, G) int array.
Mode-fixed NLP: the group's lam = e_mode (constants); every other row of the model is kept, so a solution is
feasible for the original model (checked with incumbent.generic_report, viol <= 1e-7).

Samplers (D-samp): 'indep' (per group, per stage, from the first moments; tempered), 'joint' (per stage from the
second moments between groups, MM), plus argmax / sticky / minrun; then switching-time local search on the best.
Prior ablation (E7): --prior uniform replaces the moments by a uniform distribution over the modes.

  python pop_round.py --model pinch_lift --N 15 --seed 3 --traj results/e2/pl_s3_round.npz --K 16 --out results/e2/pl_s3_rnd.json
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
sys.path[:0] = [TAP, HERE]
import numpy as np


def model(name, N, seed, kw):
    from pop_root import get_model
    return get_model(name, N, seed, kw)


def groups_of(o):
    return [ix for _, ix in o.meta['groups']]


def solve_modes(o, modes, X0, U0, maxiter=1500, tol=1e-9, print_level=0):
    """IPOPT on the mode-fixed NLP. modes: (N, G) ints. Returns dict(X, U, status, s)."""
    import casadi as ca
    t0 = time.perf_counter()
    N, nx, nu = o.N, o.nx, o.nu; G = groups_of(o)
    fixed = {}
    for g, ix in enumerate(G):
        for k in range(N):
            for j, i in enumerate(ix): fixed[(k, i)] = 1. if modes[k, g] == j else 0.
    Zx = ca.SX.sym('x', N, nx)
    X = [[float(v) for v in o.x0]] + [[Zx[k, i] * float(o.xscale[i]) for i in range(nx)] for k in range(N)]
    uvars = []; U = []
    for k in range(N):
        row = []
        for i in range(nu):
            if (k, i) in fixed: row.append(fixed[(k, i)])
            else:
                v = ca.SX.sym(f'u{k}_{i}'); uvars.append((k, i, v)); row.append(v * float(o.uscale[i]))
        U.append(row)
    eq = []; ineq = []; J = 0
    for k in range(N):
        x, u, xn = X[k], U[k], X[k + 1]
        eq += list(o.dynamics(x, u, xn)) + list(o.state_eq(xn)) + [xn[i] - x[j] for i, j in (o.alias or {}).items()]
        eq += list(o.stage_eq(x, u, xn) if o.stage_eq else [])
        ineq += list(o.state_ineq(xn)) + list(o.input_ineq(u)) + list(o.stage_ineq(x, u, xn) if o.stage_ineq else [])
        J = J + o.cost(x, u, xn, k)
    E = []; I = []
    for e in eq:
        e = ca.SX(e)
        if e.is_constant():
            if abs(float(ca.DM(e))) > 1e-12: return dict(status='const_eq_violated', s=0., X=None, U=None)
        else: E.append(e)
    for g in ineq:
        g = ca.SX(g)
        if g.is_constant():
            if float(ca.DM(g)) < -1e-12: return dict(status='const_ineq_violated', s=0., X=None, U=None)
        else: I.append(g)
    zu = ca.vertcat(*[v for _, _, v in uvars]); z = ca.vertcat(ca.reshape(Zx.T, -1, 1), zu)
    g = ca.vertcat(*E, *I); ne, ni = len(E), len(I)
    S = ca.nlpsol('S', 'ipopt', dict(x=z, f=J, g=g), {'ipopt.print_level': print_level, 'print_time': 0, 'ipopt.max_iter': maxiter,
                  'ipopt.tol': tol, 'ipopt.constr_viol_tol': 1e-9, 'ipopt.sb': 'yes'})
    z0 = np.r_[(np.asarray(X0[1:]) / o.xscale).ravel(), [U0[k][i] / o.uscale[i] for k, i, _ in uvars]]
    r = S(x0=z0, lbg=np.zeros(ne + ni), ubg=np.r_[np.zeros(ne), np.full(ni, np.inf)])
    zs = np.asarray(r['x']).ravel()
    Xo = np.vstack([o.x0, zs[:N * nx].reshape(N, nx) * o.xscale]); Uo = np.zeros((N, nu))
    for (k, i), v in fixed.items(): Uo[k, i] = v
    for (k, i, _), v in zip(uvars, zs[N * nx:]): Uo[k, i] = v * o.uscale[i]
    return dict(X=Xo, U=Uo, status=S.stats()['return_status'], s=time.perf_counter() - t0)


def check(o, X, U):
    import incumbent as INC
    rep = INC.generic_report(o, X, U)
    return bool(rep['feasible']), float(rep['max_constraint_violation']), float(INC.cost(o, X, U))


def modes_of(o, U):
    return np.stack([np.asarray(U)[:, ix].argmax(1) for ix in groups_of(o)], 1)


def probs(o, U):
    """(N, G, M) from the first moments."""
    P = np.stack([np.clip(np.asarray(U)[:, ix], 0, None) for ix in groups_of(o)], 1)
    return P / np.maximum(P.sum(-1, keepdims=True), 1e-12)


def runs(m):
    b = [0] + [k for k in range(1, len(m)) if m[k] != m[k - 1]] + [len(m)]
    return [(b[i], b[i + 1], m[b[i]]) for i in range(len(b) - 1)]


def candidates(o, P, MM, rng, K, sampler='indep', temp=1.0):
    """argmax, sticky, minrun, then sampled sequences until K distinct candidates (K counts all of them)."""
    N, Gn, M = P.shape; C = {}
    am = P.argmax(-1); C['argmax'] = am
    conf = P.max(-1)
    for tau in (.5, .7):
        m = am.copy()
        for k in range(1, N):
            for g in range(Gn):
                if conf[k, g] < tau: m[k, g] = m[k - 1, g]
        C[f'sticky{tau}'] = m
    for L in (2, 3):
        m = am.copy()
        for g in range(Gn):
            for (a, b, v) in runs(am[:, g]):
                if b - a < L and a > 0: m[a:b, g] = m[a - 1, g]
        C[f'minrun{L}'] = m
    Q = P ** (1 / temp); Q = Q / Q.sum(-1, keepdims=True)
    tries = 0
    while len({tuple(map(tuple, v)) for v in C.values()}) < K and tries < 50 * K:
        tries += 1
        m = np.zeros((N, Gn), int)
        for k in range(N):
            if sampler == 'joint' and MM is not None and Gn == 2 and np.isfinite(MM[k, 0, 1]).all():
                J = np.clip(MM[k, 0, 1], 0, None) ** (1 / temp); J = J / max(J.sum(), 1e-12)
                f = rng.choice(M * M, p=J.ravel()); m[k] = (f // M, f % M)
            else:
                for g in range(Gn): m[k, g] = rng.choice(M, p=Q[k, g])
        C[f'sample{tries}'] = m
    out = {}; seen = set()
    for k, m in C.items():
        t = tuple(map(tuple, m))
        if t not in seen: seen.add(t); out[k] = np.asarray(m, int)
        if len(out) >= K: break
    return out


def adjacency(o):
    """adj[a, b]: mode b may follow mode a (a pad point satisfies both modes' knot sets at the shared knot); LP per pair.
    Uses o.meta['knot_sets'] (list per mode of (A_eq, b_eq, A_ub, b_ub) in the contact point's coordinates)."""
    from scipy.optimize import linprog
    K = o.meta.get('knot_sets')
    if K is None: return None
    M = len(K); adj = np.zeros((M, M), bool)
    for a in range(M):
        for b in range(M):
            Ae = list(K[a][0]) + list(K[b][0]); be = list(K[a][1]) + list(K[b][1])
            Au = list(K[a][2]) + list(K[b][2]); bu = list(K[a][3]) + list(K[b][3])
            dim = len((Ae or Au)[0])
            r = linprog(np.zeros(dim), A_ub=np.array(Au) if Au else None, b_ub=np.array(bu) if bu else None,
                        A_eq=np.array(Ae) if Ae else None, b_eq=np.array(be) if be else None, bounds=[(-1, 1)] * dim)
            adj[a, b] = r.status == 0
    return adj


def _path(adj, a, b):
    """shortest mode path a -> ... -> b (BFS), excluding a, including b."""
    from collections import deque
    prev = {a: None}; q = deque([a])
    while q:
        v = q.popleft()
        if v == b: break
        for w in np.nonzero(adj[v])[0]:
            if w not in prev: prev[w] = v; q.append(w)
    if b not in prev: return None
    p = []; v = b
    while v != a: p.append(v); v = prev[v]
    return p[::-1]


def repair(m, adj):
    """Make every per-group transition legal: where mode b cannot follow mode a, insert the shortest transit path and
    push the rest of the sequence later (truncated to N). Contacts are made later, never earlier; step 0 is kept."""
    N, Gn = m.shape; out = np.zeros_like(m)
    for g in range(Gn):
        seq = [int(m[0, g])]
        for k in range(1, N):
            a, b = seq[-1], int(m[k, g])
            if not adj[a, b]:
                p = _path(adj, a, b)
                if p is None: return None
                seq += p
            else: seq.append(b)
            if len(seq) >= N: break
        out[:, g] = (seq + [seq[-1]] * N)[:N]
    return out


def delay(m, d):
    """events d steps later: m'[k] = m[max(k - d, 0)]; d is an int (all groups) or a tuple (one delay per group)."""
    d = (d,) * m.shape[1] if np.isscalar(d) else d
    out = m.copy()
    for g, dg in enumerate(d):
        if dg > 0: out[:, g] = np.r_[[m[0, g]] * dg, m[:-dg, g]]
    return out


def start_modes(o, tol=1e-9):
    """S[g, m]: mode m of group g is admissible at step 0 (the group's contact point at x0 lies in mode m's knot set)."""
    K = o.meta['knot_sets']; pts = o.meta['pad_points'](np.asarray(o.x0, float)); S = np.zeros((len(pts), len(K)), bool)
    for g, r in enumerate(pts):
        r = np.asarray(r, float)
        for m, (Ae, be, Au, bu) in enumerate(K):
            ok = all(abs(np.dot(a, r) - b) <= 1e-6 for a, b in zip(Ae, be)) and all(np.dot(a, r) <= b + tol for a, b in zip(Au, bu))
            S[g, m] = ok
    return S


def _trans(A, eps):
    """transition weights: legal moves only; staying weighted 1, switching eps (HMM switching prior of the sampler)."""
    return A * np.where(np.eye(len(A), dtype=bool), 1.0, eps)


def viterbi(P, A, S, eps=1.0):
    N, M = P.shape; L = np.log(np.clip(P, 1e-9, None)); NEG = -1e18; W = _trans(A, eps)
    LW = np.where(W > 0, np.log(np.where(W > 0, W, 1.0)), NEG)
    V = np.where(S, L[0], NEG); B = np.zeros((N, M), int)
    for k in range(1, N):
        sc = V[:, None] + LW; B[k] = sc.argmax(0); V = sc.max(0) + L[k]
    m = np.zeros(N, int); m[-1] = V.argmax()
    for k in range(N - 1, 0, -1): m[k - 1] = B[k, m[k]]
    return m


def ffbs(P, A, S, rng, temp=1.0, eps=1.0):
    """forward-filtering backward-sampling of a mode path that is legal in the transition graph A from start set S."""
    N, M = P.shape; Q = np.clip(P, 1e-9, None) ** (1 / temp); Af = _trans(A, eps)
    al = np.zeros((N, M)); al[0] = Q[0] * S; al[0] /= al[0].sum()
    for k in range(1, N):
        a = (al[k - 1] @ Af) * Q[k]; al[k] = a / a.sum()
    m = np.zeros(N, int); m[-1] = rng.choice(M, p=al[-1])
    for k in range(N - 2, -1, -1):
        w = al[k] * Af[:, m[k + 1]]; m[k] = rng.choice(M, p=w / w.sum())
    return m


def markov_candidates(o, P, rng, K, temps=(1.0, 2.0), eps=0.1):
    """Transition-restricted sampler (E1's Markov sampler generalized to several contact points): per group, Viterbi and
    FFBS paths under the relaxation's marginals, legal in the mode-adjacency graph from the start modes. Groups are
    sampled independently; tempering supplies switching-time variety (no delay grid)."""
    A = adjacency(o); S = start_modes(o); N, Gn, M = P.shape
    C = {'viterbi': np.stack([viterbi(P[:, g], A, S[g], eps) for g in range(Gn)], 1)}
    seen = {tuple(map(tuple, C['viterbi']))}; tries = 0
    while len(C) < K and tries < 50 * K:
        tries += 1; t = temps[tries % len(temps)]
        m = np.stack([ffbs(P[:, g], A, S[g], rng, t, eps) for g in range(Gn)], 1)
        key = tuple(map(tuple, m))
        if key in seen: continue
        seen.add(key); C[f'ffbs{t:g}_{tries}'] = m
    return C, A, S


def neighbors(m, P):
    N, Gn = m.shape; out = []
    for g in range(Gn):
        R = runs(m[:, g])
        for i in range(1, len(R)):
            a = R[i][0]
            for d in (-2, -1, 1, 2):
                mm = m.copy()
                if d < 0: mm[max(a + d, 0):a, g] = R[i][2]
                else: mm[a:min(a + d, N), g] = R[i - 1][2]
                out.append(('shift', mm))
        for i, (a, b, v) in enumerate(R):
            if b - a <= 2:
                if i > 0: mm = m.copy(); mm[a:b, g] = R[i - 1][2]; out.append(('mergeL', mm))
                if i + 1 < len(R): mm = m.copy(); mm[a:b, g] = R[i + 1][2]; out.append(('mergeR', mm))
    seen = set(); res = []
    for t, mm in out:
        key = tuple(map(tuple, mm))
        if key not in seen and key != tuple(map(tuple, m)): seen.add(key); res.append((t, mm))
    return res


def guess_for(o, modes, X0, U0):
    U = np.array(U0, float).copy(); X = np.array(X0, float).copy(); X[0] = o.x0
    for g, ix in enumerate(groups_of(o)): U[:, ix] = np.eye(len(ix))[modes[:, g]]
    return X, U


def evaluate(args):
    name, N, seed, kw, modes, guesses, maxiter = args
    o = model(name, N, seed, kw); best = None; tt = 0.
    for gi, (X0, U0) in enumerate(guesses):
        Xg, Ug = guess_for(o, modes, X0, U0)
        try: r = solve_modes(o, modes, Xg, Ug, maxiter=maxiter)
        except Exception as e: r = dict(status=f'err {type(e).__name__}: {str(e)[:100]}', s=0., X=None)
        tt += r['s']
        if r.get('X') is None: r = dict(r, feasible=False, cost=np.inf, viol=np.inf)
        else:
            ok, v, c = check(o, r['X'], r['U']); r = dict(r, feasible=ok, viol=v, cost=c if ok else np.inf, raw_cost=c, guess=gi)
        if best is None or (r['feasible'] and r['cost'] < best['cost']) or (not best['feasible'] and r['viol'] < best['viol']): best = r
    best['s'] = tt
    return best


def classify(o, X, U):
    """pinch / grip3d models: LIFT-HELD (cube rises only on steps where both pads hold opposite side faces), ONE-SIDED, NONE."""
    if o.name.startswith('pinch'):
        m = modes_of(o, U); cz = X[:, 1]; held = (m[:, 0] == 0) & (m[:, 1] == 1)
    elif o.name == 'grip3d':
        m = modes_of(o, U); cz = X[:, 2]
        held = ((m[:, 0] == 0) & (m[:, 1] == 1)) | ((m[:, 0] == 1) & (m[:, 1] == 0)) | ((m[:, 0] == 2) & (m[:, 1] == 3)) | ((m[:, 0] == 3) & (m[:, 1] == 2))
    else: return None
    rise = np.diff(cz) > 1e-4
    if not rise.any(): return 'NONE'
    if held[rise].all(): return 'LIFT-HELD'
    return 'ONE-SIDED'


def main():
    import argparse
    from multiprocessing import get_context
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True); p.add_argument('--N', type=int, required=True); p.add_argument('--seed', type=int, default=-1)
    p.add_argument('--kw', default='{}'); p.add_argument('--traj', default='', help='npz from pop_root (X_round, U_round, ML, MM)')
    p.add_argument('--prior', default='moments', choices=['moments', 'uniform'])
    p.add_argument('--sampler', default='indep', choices=['indep', 'joint', 'markov']); p.add_argument('--temp', type=float, default=1.0)
    p.add_argument('--K', type=int, default=16); p.add_argument('--workers', type=int, default=8)
    p.add_argument('--rounds', type=int, default=3); p.add_argument('--budget', type=float, default=600.)
    p.add_argument('--maxiter', type=int, default=1500); p.add_argument('--rseed', type=int, default=0)
    p.add_argument('--top', type=int, default=4, help='distinct plans saved for the hand-off')
    p.add_argument('--switch-eps', type=float, default=0.1, help='markov sampler: weight of a mode switch vs staying (1 = no prior)')
    p.add_argument('--repair', type=int, default=1); p.add_argument('--delays', type=int, default=4)
    p.add_argument('--out', required=True)
    a = p.parse_args(); kw = json.loads(a.kw)
    T0 = time.perf_counter(); o = model(a.model, a.N, a.seed, kw); rng = np.random.default_rng(a.rseed)
    Gn = len(groups_of(o)); M = len(groups_of(o)[0])
    if a.traj:
        z = np.load(a.traj); X0, U0 = z['X_round'], z['U_round']; MM = z['MM'] if 'MM' in z.files else None
    else:
        X0 = np.repeat(o.x0[None], a.N + 1, 0); U0 = np.zeros((a.N, o.nu)); MM = None
    P = probs(o, U0) if a.prior == 'moments' else np.full((a.N, Gn, M), 1. / M)
    if a.prior == 'uniform': MM = None
    if a.sampler == 'markov':
        C, _A, _S = markov_candidates(o, P, rng, a.K, eps=a.switch_eps)
        adj = None
        print(f'markov: {len(C)} legal candidates; start modes {[np.nonzero(r)[0].tolist() for r in _S]}', flush=True)
    else:
        C = candidates(o, P, MM, rng, a.K, a.sampler, a.temp)
    adj = adjacency(o) if (a.repair and a.sampler != 'markov') else None
    if adj is not None:
        C2 = {}; seen = set()
        for tag, m in C.items():
            import itertools
            for d in itertools.product(range(a.delays + 1), repeat=len(groups_of(o))):
                mm = repair(delay(m, d), adj)
                if mm is None: continue
                key = tuple(map(tuple, mm))
                if key not in seen: seen.add(key); C2[f'{tag}_r' + ''.join(map(str, d))] = mm
        print(f'repair: {len(C)} sampled -> {len(C2)} legal candidates (delays 0..{a.delays})', flush=True)
        C = C2
    ctx = get_context('spawn'); pool = ctx.Pool(a.workers)
    log = []; best = None; feas = []
    def run_batch(items):
        nonlocal best
        G = [(X0, U0)] + ([(best[2], best[3])] if best is not None else [])
        res = pool.map(evaluate, [(a.model, a.N, a.seed, kw, m, G, a.maxiter) for _, m in items])
        for (tag, m), r in zip(items, res):
            cls = classify(o, r['X'], r['U']) if r['feasible'] else None
            rec = dict(tag=tag, modes=[''.join(map(str, m[:, g])) for g in range(Gn)], cost=float(r['cost']), feasible=bool(r['feasible']),
                       viol=float(r['viol']), status=r['status'], s=round(r['s'], 2), cls=cls, t=round(time.perf_counter() - T0, 1))
            log.append(rec)
            if r['feasible']: feas.append((rec, m, r['X'], r['U']))
            if r['feasible'] and (best is None or r['cost'] < best[0]['cost'] - 1e-9): best = (rec, m, r['X'], r['U'])
    run_batch(list(C.items()))
    n_base = len(C); base_feas = sum(r['feasible'] for r in log)
    print(f'base: {n_base} candidates, {base_feas} feasible, best {best[0]["cost"] if best else None} t={time.perf_counter()-T0:.0f}s', flush=True)
    tried = {tuple(map(tuple, m)) for m in C.values()}
    for rd in range(a.rounds):
        if best is None or time.perf_counter() - T0 > a.budget: break
        nb = [(t, m) for t, m in neighbors(best[1], P) if tuple(map(tuple, m)) not in tried]
        if not nb: break
        old = best[0]['cost']; run_batch([(f'ls{rd}_{t}', m) for t, m in nb]); tried |= {tuple(map(tuple, m)) for _, m in nb}
        print(f'round {rd}: {len(nb)} nbrs, best {best[0]["cost"]:.5f} t={time.perf_counter()-T0:.0f}s', flush=True)
        if best[0]['cost'] > old - 1e-6: break
    pool.close()
    out = dict(model=a.model, N=a.N, seed=a.seed, kw=kw, prior=a.prior, sampler=a.sampler, K=a.K, n_base=n_base, base_feasible=base_feas,
               n_eval=len(log), log=log)
    if best is not None:
        rec, m, X, U = best
        out.update(best_cost=rec['cost'], best_tag=rec['tag'], best_modes=rec['modes'], best_cls=rec['cls'])
        # top-4 distinct plans (by cost) for the hand-off
        top = []; seen = set()
        for r_, m_, X_, U_ in sorted(feas, key=lambda t: t[0]['cost']):
            key = tuple(map(tuple, m_))
            if key in seen: continue
            seen.add(key); top.append((r_, X_, U_))
            if len(top) >= a.top: break
        np.savez_compressed(a.out.replace('.json', '_plans.npz'), X=np.stack([t[1] for t in top]), U=np.stack([t[2] for t in top]),
                            cost=np.array([t[0]['cost'] for t in top]))
        out['top_costs'] = [t[0]['cost'] for t in top]; out['top_cls'] = [t[0]['cls'] for t in top]
    out['base_cls'] = {c: sum(1 for r in log[:n_base] if r['cls'] == c) for c in ('LIFT-HELD', 'ONE-SIDED', 'NONE')}
    out['total_s'] = time.perf_counter() - T0
    open(a.out, 'w').write(json.dumps(out, indent=1, default=float))
    print('RESULT', json.dumps({k: v for k, v in out.items() if k != 'log'}, default=float), flush=True)


if __name__ == '__main__': main()
