"""MFX by batched IP-PAS: every mode-fixed NLP of every seed solved in ONE vmapped, jitted IP-PAS call (GPU).

Same candidates as pop_round.py --sampler markov (Viterbi + FFBS on the mode-adjacency graph) and the same exact check
(incumbent.generic_report on the original model, viol <= 1e-7); only the MFX solver differs (IPOPT -> IP-PAS).

Formulation (model-agnostic; works for any pop_models StromOCP with meta['groups']):
  state  X_k = [x_k / xscale, clock]                   clock = k exactly (dynamics clock + 1): the stage index
  input  W_k = [u_free / uscale, x_{k+1} / xscale, a]   x_{k+1} lifted into W (IP-PAS dynamics are explicit), a = slacks
  dynamics X_{k+1} = [W_k(x_{k+1}), clock + 1]
  modes  fixed per problem: P['lam'][k] (one-hot per group), indexed by the clock
  rows   the model's equality rows (dynamics + state_eq + stage_eq) and inequality rows (state / input / stage)
         a row that is identically zero for the stage's modes (an inactive mode-gated row) would make the KKT system
         singular, so it is replaced by a_row = 0 (equalities) or 1 >= 0 (inequalities); the per-stage activity masks are
         computed once per mode combination by evaluating the rows (P['meq'][k], P['min'][k])
  cost   the model's stage cost; its last-stage weight is selected by the clock (cost(., N-1) vs cost(., 0))

  python pop_round_ippas.py --model pinch_lift --N 15 --seeds 0-19 --kw '{"dmax":0.03,"pad_dz":0.02}' \
      --traj 'results/e2/ts_A_s{seed}_round.npz' --K 32 --top 8 --out results/e2/ipr_A
-> <out>_s<seed>.json (same fields as pop_round.py) and <out>_s<seed>_plans.npz (top plans).
"""
import os, sys, json, time, argparse, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
sys.path[:0] = [TAP, HERE]
import numpy as np


def seeds_of(s):
    out = []
    for p in s.split(','):
        if '-' in p: a, b = p.split('-'); out += list(range(int(a), int(b) + 1))
        else: out.append(int(p))
    return out


class Batched:
    def __init__(self, o, max_iter=200, tol=1e-9):
        import jax, jax.numpy as jnp
        from mujodico.trajopt._src.fatrop_ref import ippas
        self.jax, self.jnp, self.ippas = jax, jnp, ippas
        self.o = o; N, nx, nu = o.N, o.nx, o.nu
        G = [ix for _, ix in o.meta['groups']]; self.G = G
        self.lam_idx = np.array(sum(G, [])); self.free_idx = np.array([i for i in range(nu) if i not in set(self.lam_idx)])
        self.nf = len(self.free_idx); self.xs = np.asarray(o.xscale, float); self.us = np.asarray(o.uscale, float)
        # row counts and activity masks per mode combination (rows depend on the modes only through the lam values)
        rng = np.random.default_rng(0)
        def rows(x, u, xn):
            e = list(o.dynamics(x, u, xn)) + list(o.state_eq(xn)) + list(o.stage_eq(x, u, xn) if o.stage_eq else [])
            g = list(o.state_ineq(xn)) + list(o.input_ineq(u)) + list(o.stage_ineq(x, u, xn) if o.stage_ineq else [])
            return e, g
        self.rows = rows
        x, u, xn = rng.standard_normal(nx), rng.standard_normal(nu), rng.standard_normal(nx)
        e, g = rows(x, u, xn); self.neq, self.nin = len(e), len(g)
        self._mask_cache = {}
        # the cost may depend on k only through the last-stage weight: check
        c0 = o.cost(x, u, xn, 0); c1 = o.cost(x, u, xn, 1 if N > 2 else 0)
        assert abs(float(c0) - float(c1)) < 1e-9, 'cost depends on k beyond the last stage'
        self.N, self.nx, self.nu = N, nx, nu
        NX, NW = nx + 1, self.nf + nx + 2 * self.neq
        lam_idx, free_idx, xs, us, nf, neq = (self.lam_idx, self.free_idx, jnp.asarray(self.xs), jnp.asarray(self.us),
                                              self.nf, self.neq)

        def unpack(X, W, P):
            k = jnp.clip(jnp.round(X[-1]).astype(jnp.int32), 0, N - 1)
            x = X[:nx] * xs; xn = W[nf:nf + nx] * xs
            u = jnp.zeros(nu).at[free_idx].set(W[:nf] * us[free_idx]).at[lam_idx].set(P['lam'][k])
            return k, x, u, xn

        def as_vec(r):
            return jnp.stack([jnp.asarray(v, jnp.float64) * jnp.ones(()) for v in r]) if len(r) else jnp.zeros(0)

        P0 = {'lam': jnp.zeros((N, len(lam_idx))), 'meq': jnp.ones((N, neq)), 'mnx': jnp.zeros((N, neq)),
              'min': jnp.ones((N, self.nin))}   # shape probes

        def eq(X, W, Xn=None, P=None):
            P = P0 if P is None else P
            k, x, u, xn = unpack(X, W, P); e, _ = rows(list(x), list(u), list(xn))
            # rows of stage k+1 that depend on its start state only, evaluated on x_{k+1} (= W here): a row with no input
            # dependence would leave the stage's equality Jacobian rank-deficient in w (Riccati elimination fails)
            k1 = jnp.minimum(k + 1, N - 1)
            u1 = jnp.zeros(nu).at[lam_idx].set(P['lam'][k1])
            e1, _ = rows(list(xn), list(u1), list(xn))
            m, mn = P['meq'][k], P['mnx'][k]
            a1, a2 = W[nf + nx:nf + nx + neq], W[nf + nx + neq:]
            return jnp.concatenate([m * as_vec(e) + (1 - m) * a1, mn * as_vec(e1) + (1 - mn) * a2])

        def ineq(X, W, P=None):
            P = P0 if P is None else P
            k, x, u, xn = unpack(X, W, P); _, g = rows(list(x), list(u), list(xn))
            m = P['min'][k]; return m * as_vec(g) + (1 - m)

        def dyn(X, W):
            return jnp.concatenate([W[nf:nf + nx], X[-1:] + 1.0])

        def cost(X, W, P):
            k, x, u, xn = unpack(X, W, P['m'] if isinstance(P, dict) and 'm' in P else P0)
            cm = o.cost(list(x), list(u), list(xn), 0); cl = o.cost(list(x), list(u), list(xn), N - 1)
            return jnp.where(k == N - 1, cl, cm) + 1e-8 * jnp.sum(W[nf + nx:] ** 2)

        opts = ippas.IpPasOptions(max_iter=max_iter, tol=tol, acceptable_tol=1e-7, constr_viol_tol=1e-9)
        self.solver = ippas.IpPasSolver(horizon=N, nx=NX, nw=NW, stage_cost=cost, terminal_cost=lambda X, P: 0.0 * X[0],
                                        dynamics=dyn, stage_equality=eq, stage_inequality=ineq,
                                        ineq_lb=np.zeros(self.nin), ineq_ub=np.full(self.nin, np.inf),
                                        hessian_mode='exact_lagrangian', linear_backend='pas', options=opts,
                                        equality_param='m', ineq_param='m')
        self.max_iter = max_iter; self._fn = {}

    def masks(self, modes_k):
        """(eq_mask, ineq_mask, const_ok) for one stage's mode tuple (cached)."""
        key = tuple(int(v) for v in modes_k)
        if key in self._mask_cache: return self._mask_cache[key]
        o = self.o; lam = np.zeros(len(self.lam_idx)); off = 0
        for g, ix in enumerate(self.G): lam[off + key[g]] = 1; off += len(ix)
        rng = np.random.default_rng(1); vals_e, vals_g = [], []
        for _ in range(2):
            x, xn = rng.standard_normal(o.nx), rng.standard_normal(o.nx); u = rng.standard_normal(o.nu); u[self.lam_idx] = lam
            e, g = self.rows(x, u, xn); vals_e.append(np.array(e, float)); vals_g.append(np.array(g, float))
        e0, e1 = vals_e; g0, g1 = vals_g
        zero_e = (np.abs(e0) < 1e-12) & (np.abs(e1) < 1e-12); zero_g = (np.abs(g0) < 1e-12) & (np.abs(g1) < 1e-12)
        out = ((~zero_e).astype(float), (~zero_g).astype(float), True)
        self._mask_cache[key] = out
        return out

    def _lam(self, mk):
        lam = np.zeros(len(self.lam_idx)); off = 0
        for g, ix in enumerate(self.G): lam[off + int(mk[g])] = 1; off += len(ix)
        return lam

    def _eval(self, x, u, xn):
        e, g = self.rows(x, u, xn); return np.array(e, float), np.array(g, float)

    def _deps(self, mk):
        """(x_only, xn_only) boolean masks of the equality rows for one stage's modes (row unchanged when the other
        arguments change)."""
        key = ('deps',) + tuple(int(v) for v in mk)
        if key in self._mask_cache: return self._mask_cache[key]
        o = self.o; rng = np.random.default_rng(2); lam = self._lam(mk)
        def U():
            u = rng.standard_normal(o.nu); u[self.lam_idx] = lam; return u
        x, xn = rng.standard_normal(o.nx), rng.standard_normal(o.nx)
        e0, _ = self._eval(x, U(), xn)
        e1, _ = self._eval(x, U(), rng.standard_normal(o.nx))          # x fixed
        e2, _ = self._eval(rng.standard_normal(o.nx), U(), xn)         # xn fixed
        out = (np.abs(e0 - e1) < 1e-12, np.abs(e0 - e2) < 1e-12)
        self._mask_cache[key] = out
        return out

    def _dups(self, mp, mk):
        """equality rows of a stage with modes mk that repeat an active end-state row of the previous stage (modes mp)."""
        key = ('dup',) + tuple(int(v) for v in mp) + tuple(int(v) for v in mk)
        if key in self._mask_cache: return self._mask_cache[key]
        o = self.o; rng = np.random.default_rng(3)
        ap, _, _ = self.masks(mp); ak, _, _ = self.masks(mk)
        _, xn_only_p = self._deps(mp); x_only_k, _ = self._deps(mk)
        lp, lk = self._lam(mp), self._lam(mk)
        vals_p, vals_k = [], []
        for _ in range(2):
            v = rng.standard_normal(o.nx)
            up = rng.standard_normal(o.nu); up[self.lam_idx] = lp; uk = rng.standard_normal(o.nu); uk[self.lam_idx] = lk
            ep, _ = self._eval(rng.standard_normal(o.nx), up, v); ek, _ = self._eval(v, uk, rng.standard_normal(o.nx))
            vals_p.append(ep); vals_k.append(ek)
        dup = np.zeros(self.neq, bool)
        cand_p = [i for i in range(self.neq) if ap[i] and xn_only_p[i]]
        for j in range(self.neq):
            if not (ak[j] and x_only_k[j]): continue
            for i in cand_p:
                a0, a1 = vals_p[0][i], vals_p[1][i]; b0, b1 = vals_k[0][j], vals_k[1][j]
                if abs(b0) > 1e-9 and abs(b1) > 1e-9 and abs(a0 / b0 - a1 / b1) < 1e-9 * max(1, abs(a0 / b0)):
                    dup[j] = True; break
        self._mask_cache[key] = dup
        return dup

    def problem(self, x0, modes, X0, U0):
        """params + initial (X, W) for one candidate (modes (N, G))."""
        N, nx = self.N, self.nx
        lam = np.zeros((N, len(self.lam_idx))); meq = np.zeros((N, self.neq)); mi = np.zeros((N, self.nin)); mnx = np.zeros((N, self.neq))
        ok = True
        for k in range(N):
            lam[k] = self._lam(modes[k])
            a_e, a_g, _ = self.masks(modes[k]); meq[k], mi[k] = a_e.copy(), a_g.copy()
            if k == 0:   # rows on the fixed initial state only: data conditions (check, then drop: they repeat x_0 = data)
                x_only, _ = self._deps(modes[0])
                u = np.zeros(self.nu); u[self.lam_idx] = lam[0]
                e, g = self._eval(np.asarray(x0, float), u, np.asarray(X0[1], float))
                for r in np.nonzero(x_only & (a_e > 0))[0]:
                    if abs(e[r]) > 1e-9: ok = False
                    meq[0, r] = 0.0
            else:
                x_only, _ = self._deps(modes[k])
                move = x_only & (a_e > 0) & ~self._dups(modes[k - 1], modes[k])
                mnx[k - 1][move] = 1.0                       # evaluated at stage k-1 on x_k
                meq[k][x_only] = 0.0                         # removed here (moved, a duplicate, or inactive)
        self.last_ok = ok
        Xs = np.c_[np.asarray(X0, float) / self.xs, np.arange(N + 1)]; Xs[0, :nx] = np.asarray(x0) / self.xs
        W = np.c_[np.asarray(U0, float)[:, self.free_idx] / self.us[self.free_idx], Xs[1:, :nx], np.zeros((N, 2 * self.neq))]
        P = {'x0': Xs[0].copy(), 'm': {'lam': lam, 'meq': meq, 'mnx': mnx, 'min': mi}}
        return P, Xs, W

    def solve(self, probs):
        """probs: list of (P, X, W). One vmapped call; returns list of (X (N+1, nx), U (N, nu), status)."""
        jax, jnp, ippas = self.jax, self.jnp, self.ippas
        B = len(probs)
        P = jax.tree.map(lambda *l: jnp.stack([jnp.asarray(v) for v in l]), *[p for p, _, _ in probs])
        X = jnp.stack([jnp.asarray(x) for _, x, _ in probs]); W = jnp.stack([jnp.asarray(w) for _, _, w in probs])
        key = B
        if key not in self._fn:
            f = jax.jit(jax.vmap(self.solver._solve_impl, in_axes=(0, 0, 0, None), axis_name='many'))
            ippas.VMAP_AXIS[0] = 'many'
            try: low = f.lower(P, X, W, jnp.asarray(self.max_iter))
            finally: ippas.VMAP_AXIS[0] = None
            self._fn[key] = low.compile()
        S = self._fn[key](P, X, W, jnp.asarray(self.max_iter))
        Xo = np.asarray(S.cur.x); Wo = np.asarray(S.cur.w); st = np.asarray(S.status)
        out = []
        for b in range(B):
            x = Xo[b, :, :self.nx] * self.xs
            u = np.zeros((self.N, self.nu)); u[:, self.free_idx] = Wo[b, :, :self.nf] * self.us[self.free_idx]
            u[:, self.lam_idx] = np.asarray(P['m']['lam'][b])
            out.append((x, u, int(st[b])))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--N', type=int, required=True); ap.add_argument('--seeds', required=True)
    ap.add_argument('--kw', default='{}'); ap.add_argument('--traj', required=True, help="pattern with {seed}: pop_mroot npz")
    ap.add_argument('--K', type=int, default=32); ap.add_argument('--top', type=int, default=8); ap.add_argument('--rseed', type=int, default=0)
    ap.add_argument('--switch-eps', type=float, default=0.1); ap.add_argument('--max-iter', type=int, default=200)
    ap.add_argument('--pad', type=int, default=0, help='pad the batch to a multiple (one compile for repeated sizes)')
    ap.add_argument('--repeat', type=int, default=1); ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(); kw = json.loads(a.kw); seeds = seeds_of(a.seeds)
    import pop_round as R, incumbent as INC
    from pop_root import get_model
    T0 = time.perf_counter()
    o = get_model(a.model, a.N, seeds[0], kw); B = Batched(o, max_iter=a.max_iter)
    items = []   # (seed, tag, modes, problem)
    t = time.perf_counter()
    for s in seeds:
        os_ = get_model(a.model, a.N, s, kw); z = np.load(a.traj.format(seed=s))
        P = R.probs(os_, z['U_round']); C, _, _ = R.markov_candidates(os_, P, np.random.default_rng(a.rseed), a.K, eps=a.switch_eps)
        for tag, m in C.items():
            Xg, Ug = R.guess_for(os_, m, z['X_round'], z['U_round'])
            pr = B.problem(os_.x0, m, Xg, Ug)
            if B.last_ok: items.append((s, tag, m, os_, pr))
            else: n_skip = globals().setdefault('N_SKIP', [0]); n_skip[0] += 1
    t_build = time.perf_counter() - t
    t = time.perf_counter()
    probs = [it[4] for it in items]
    C = a.chunk or len(probs)
    chunks = [probs[i:i + C] for i in range(0, len(probs), C)]
    chunks[-1] = chunks[-1] + [chunks[-1][-1]] * (C - len(chunks[-1]))      # pad: one compiled size
    res = []; t_first = None
    for ch in chunks:
        t1 = time.perf_counter(); res += B.solve(ch)
        if t_first is None: t_first = time.perf_counter() - t1
    res = res[:len(items)]
    t_solve = time.perf_counter() - t; t_solve2 = None
    if a.repeat:   # the same compiled chunk again: steady-state time per chunk (the first call includes the compile)
        t = time.perf_counter(); B.solve(chunks[0]); t_solve2 = (time.perf_counter() - t) * len(chunks)
    print(f'chunks {len(chunks)} x {C}: first chunk (compile + solve) {t_first:.1f}s, all {t_solve:.1f}s', flush=True)
    t = time.perf_counter()
    by = {}
    for (s, tag, m, os_, _), (X, U, st) in zip(items, res):
        rep = INC.generic_report(os_, X, U); ok = bool(rep['feasible']); c = float(INC.cost(os_, X, U))
        cls = R.classify(os_, X, U) if ok else None
        by.setdefault(s, []).append(dict(tag=tag, modes=[''.join(map(str, m[:, g])) for g in range(m.shape[1])], feasible=ok,
                                         viol=float(rep['max_constraint_violation']), cost=c if ok else float('inf'), status=st, cls=cls, X=X, U=U))
    t_check = time.perf_counter() - t
    for s, L in by.items():
        feas = sorted([r for r in L if r['feasible']], key=lambda r: r['cost'])
        top = []; seen = set()
        for r in feas:
            key = tuple(r['modes'])
            if key in seen: continue
            seen.add(key); top.append(r)
            if len(top) >= a.top: break
        out = dict(model=a.model, N=a.N, seed=s, kw=kw, solver='ippas-batched', K=a.K, n_base=len(L), base_feasible=len(feas),
                   n_eval=len(L), log=[{k: v for k, v in r.items() if k not in ('X', 'U')} for r in L],
                   batch_size=len(items), t_build=t_build, t_solve_batch=t_solve, t_solve_steady=t_solve2, t_check=t_check, total_s=(t_build + t_solve + t_check) / len(by))
        if top:
            out.update(best_cost=top[0]['cost'], best_cls=top[0]['cls'], best_modes=top[0]['modes'],
                       top_costs=[r['cost'] for r in top], top_cls=[r['cls'] for r in top])
            np.savez_compressed(f'{a.out}_s{s}_plans.npz', X=np.stack([r['X'] for r in top]), U=np.stack([r['U'] for r in top]),
                                cost=np.array([r['cost'] for r in top]))
        out['base_cls'] = {c: sum(1 for r in L if r['cls'] == c) for c in ('LIFT-HELD', 'ONE-SIDED', 'NONE')}
        open(f'{a.out}_s{s}.json', 'w').write(json.dumps(out, indent=1, default=float))
    stat = np.bincount([r[2] for r in res], minlength=8)
    print('RESULT', json.dumps(dict(problems=len(items), seeds=len(by), t_build=round(t_build, 1), t_solve_batch=round(t_solve, 1), t_solve_steady=None if t_solve2 is None else round(t_solve2, 2),
                                    t_check=round(t_check, 1), total=round(time.perf_counter() - T0, 1), status_counts=stat.tolist(),
                                    feasible=sum(r['feasible'] for L in by.values() for r in L),
                                    lift_held_seeds=sum(1 for L in by.values() if any(r['cls'] == 'LIFT-HELD' for r in L)))), flush=True)


if __name__ == '__main__': main()
