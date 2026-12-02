"""MFX by batched ALPAS (tap_sos_jax.alpas_fast: augmented-Lagrangian primal-dual Newton, associative-scan Riccati, one
flat while_loop). Same candidates (pop_round markov sampler) and exact check (incumbent.generic_report, viol <= 1e-7)
as pop_round.py; only the mode-fixed NLP solver differs (IPOPT -> batched ALPAS).

Formulation: variables z_x = x / xscale, z_u = free inputs / uscale (the mode variables are not variables); the stage
class c_t = t, and the fixed modes are a per-problem table p['lam'][t] (no lax.switch: no all-branch evaluation under
vmap). g / h are the model's rows as written: identically-zero rows (inactive modes) and repeated rows are absorbed by
the augmented Lagrangian (no row-rank requirement, unlike IP-PAS). Cost: last-stage weight selected by c_t.
Batching: all candidates x seeds; lockstep-free chunks (bench_alpas_ms.chunked pattern): K iterations per call on the
still-active problems only, gathered and padded to a power of 2.

  (tap venv) python pop_round_alpas.py --model pinch_lift --N 15 --seeds 0-19 --kw '{"dmax":0.03,"pad_dz":0.02}' \
      --traj 'results/e2/ts_A_s{seed}_round.npz' --K 32 --top 8 --out results/e2/alr_A
"""
import os, sys, json, time, argparse, dataclasses
HERE = os.path.dirname(os.path.abspath(__file__)); TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
sys.path[:0] = [TAP, HERE]
os.environ.setdefault('JAX_ENABLE_X64', '1'); os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np


def seeds_of(s):
    out = []
    for p in s.split(','):
        if '-' in p: a, b = p.split('-'); out += list(range(int(a), int(b) + 1))
        else: out.append(int(p))
    return out


class BatchedAL:
    def __init__(self, o, options):
        import jax, jax.numpy as jp
        from tap_sos_jax import alpas_fast
        self.jax, self.jp, self.AF = jax, jp, alpas_fast
        self.o = o; N, nx, nu = o.N, o.nx, o.nu
        G = [ix for _, ix in o.meta['groups']]; self.G = G
        self.lam_idx = np.array(sum(G, [])); self.free_idx = np.array([i for i in range(nu) if i not in set(self.lam_idx)])
        nf = len(self.free_idx); self.nf = nf
        xs = jp.asarray(o.xscale); usf = jp.asarray(np.asarray(o.uscale)[self.free_idx])
        lam_idx, free_idx = jp.asarray(self.lam_idx), jp.asarray(self.free_idx)
        L = lambda v: [v[i] for i in range(v.shape[0])]
        stk = lambda r: jp.stack([jp.asarray(v, jp.float64) * jp.ones(()) for v in r]) if r else jp.zeros(0)
        rng = np.random.default_rng(0); x, u, xn = rng.standard_normal(nx), rng.standard_normal(nu), rng.standard_normal(nx)
        c0 = o.cost(x, u, xn, 0); c1 = o.cost(x, u, xn, 1 if N > 2 else 0)
        assert abs(float(c0) - float(c1)) < 1e-9, 'cost depends on k beyond the last stage'

        def phys(zx, zu, zy, c, p):
            u = jp.zeros(nu).at[free_idx].set(zu * usf).at[lam_idx].set(p['lam'][c])
            return L(zx * xs), L(u), L(zy * xs)

        def g(zx, zu, zy, c, p):
            x, u, y = phys(zx, zu, zy, c, p)
            r = list(o.dynamics(x, u, y)) + list(o.state_eq(y)) + list(o.stage_eq(x, u, y) if o.stage_eq else [])
            return stk(r)

        def h(zx, zu, zy, c, p):
            x, u, y = phys(zx, zu, zy, c, p)
            r = list(o.state_ineq(y)) + list(o.input_ineq(u)) + list(o.stage_ineq(x, u, y) if o.stage_ineq else [])
            return -stk(r)

        def l(zx, zu, zy, c, p):
            x, u, y = phys(zx, zu, zy, c, p)
            return jp.where(c == N - 1, jp.asarray(o.cost(x, u, y, N - 1)), jp.asarray(o.cost(x, u, y, 0)))

        lf = lambda zx, p: jp.zeros((), jp.float64)
        self.p_example = {'lam': jp.zeros((N, len(self.lam_idx)))}
        self.solver = alpas_fast.AlpasFast(l, lf, g, h, None, N, nx, nf, self.p_example)
        self.opt = options; self.cls = jp.arange(N); self._fn = {}

    def _fn_for(self, K):
        jax, jp = self.jax, self.jp
        if K not in self._fn:
            opt = dataclasses.replace(self.opt, max_iters=K)
            def f(p, x0, Zx, Zu, lam, nu, nuf, mu):
                return self.solver.solve(p, x0, self.cls, Zx, Zu, (lam, jp.zeros(0)), (nu, nuf), mu, opt)
            self._fn[K] = jax.jit(jax.vmap(f))
        return self._fn[K]

    def solve(self, problems, K=50, log=print):
        """problems: list of (lam_table (N, nlam), x0, X0, U0). Lockstep-free chunks of K iterations. Returns per problem
        (X, U, converged, iters)."""
        jp = self.jp; o = self.o; N = o.N; B = len(problems); s = self.solver
        st = dict(lam=np.stack([p[0] for p in problems]), x0=np.stack([np.asarray(p[1]) / o.xscale for p in problems]),
                  X=np.stack([np.asarray(p[2]) / o.xscale for p in problems]),
                  U=np.stack([np.asarray(p[3])[:, self.free_idx] / np.asarray(o.uscale)[self.free_idx] for p in problems]),
                  L=np.zeros((B, N, s.ng)), nu=np.zeros((B, N, s.nh)), nuf=np.zeros((B, s.nhf)), mu=np.full(B, self.opt.mu0))
        for b in range(B): st['X'][b, 0] = st['x0'][b]
        iters = np.zeros(B, int); conv = np.zeros(B, bool); calls = 0; t0 = time.perf_counter()
        fn = self._fn_for(K)
        while True:
            act = np.nonzero(~conv & (iters < self.opt.max_iters))[0]
            if len(act) == 0: break
            nb = 1 << int(np.ceil(np.log2(max(len(act), 8))))
            idx = np.concatenate([act, np.full(nb - len(act), act[0])])
            r = fn({'lam': jp.asarray(st['lam'][idx])}, jp.asarray(st['x0'][idx]), jp.asarray(st['X'][idx]), jp.asarray(st['U'][idx]),
                   jp.asarray(st['L'][idx]), jp.asarray(st['nu'][idx]), jp.asarray(st['nuf'][idx]), jp.asarray(st['mu'][idx]))
            n = len(act); calls += 1
            st['X'][act] = np.asarray(r['X'])[:n]; st['U'][act] = np.asarray(r['U'])[:n]; st['mu'][act] = np.asarray(r['mu'])[:n]
            st['L'][act] = np.asarray(r['lam'][0])[:n]; st['nu'][act] = np.asarray(r['nu'][0])[:n]; st['nuf'][act] = np.asarray(r['nu'][1])[:n]
            iters[act] += np.asarray(r['iters'])[:n]; conv[act] = np.asarray(r['converged'])[:n]
            for k_ in ('f', 'pinf', 'dinf'): st.setdefault(k_, np.full(B, np.nan))[act] = np.asarray(r[k_])[:n]
            log(f'  call {calls}: batch {nb} ({n} active), converged {conv.sum()}/{B}, t {time.perf_counter() - t0:.1f}s')
        log('  final pinf ' + ' '.join(f'{v:.1e}' for v in st['pinf']) + '\n  final dinf ' + ' '.join(f'{v:.1e}' for v in st['dinf'])
            + '\n  mu ' + ' '.join(f'{v:.0e}' for v in st['mu']))
        out = []
        for b in range(B):
            X = st['X'][b] * o.xscale; U = np.zeros((N, o.nu)); U[:, self.free_idx] = st['U'][b] * np.asarray(o.uscale)[self.free_idx]
            U[:, self.lam_idx] = st['lam'][b]
            out.append((X, U, bool(conv[b]), int(iters[b])))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--N', type=int, required=True); ap.add_argument('--seeds', required=True)
    ap.add_argument('--kw', default='{}'); ap.add_argument('--traj', required=True)
    ap.add_argument('--K', type=int, default=32); ap.add_argument('--top', type=int, default=8); ap.add_argument('--rseed', type=int, default=0)
    ap.add_argument('--switch-eps', type=float, default=0.1); ap.add_argument('--max-iters', type=int, default=600)
    ap.add_argument('--chunk-iters', type=int, default=50); ap.add_argument('--hess', default='exact')
    ap.add_argument('--reg', type=float, default=1e-6); ap.add_argument('--rounds', type=int, default=1)
    ap.add_argument('--ipopt-top', type=int, default=0); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(); kw = json.loads(a.kw); seeds = seeds_of(a.seeds)
    import jax
    import pop_round as R, incumbent as INC
    from pop_root import get_model
    from tap_sos_jax import alpas_fast
    T0 = time.perf_counter()
    o = get_model(a.model, a.N, seeds[0], kw)
    B = BatchedAL(o, alpas_fast.Options(max_iters=a.max_iters, hess=a.hess, reg=a.reg, parallel='auto'))
    items = []; probs = []
    for s in seeds:
        os_ = get_model(a.model, a.N, s, kw); z = np.load(a.traj.format(seed=s))
        P = R.probs(os_, z['U_round']); C, _, _ = R.markov_candidates(os_, P, np.random.default_rng(a.rseed), a.K, eps=a.switch_eps)
        for tag, m in C.items():
            Xg, Ug = R.guess_for(os_, m, z['X_round'], z['U_round'])
            lam = np.asarray(Ug)[:, B.lam_idx]
            items.append((s, tag, m, os_)); probs.append((lam, os_.x0, Xg, Ug))
    t_build = time.perf_counter() - T0
    t = time.perf_counter(); res = B.solve(probs, K=a.chunk_iters); t_solve = time.perf_counter() - t
    # local search (as pop_round's rounds): neighbors of each seed's best feasible mode sequence, all seeds in one batch
    t = time.perf_counter(); t_ls = 0.0
    for rd in range(a.rounds):
        best = {}
        for (s, tag, m, os_), (X, U, cv, it) in zip(items, res):
            if not INC.generic_report(os_, X, U)['feasible']: continue
            c = float(INC.cost(os_, X, U))
            if s not in best or c < best[s][0]: best[s] = (c, m, X, U, os_)
        tried = {(it_[0], tuple(map(tuple, it_[2]))) for it_ in items}
        new_items, new_probs = [], []
        for s, (c, m, X, U, os_) in best.items():
            P = R.probs(os_, np.load(a.traj.format(seed=s))['U_round'])
            for tg, mm in R.neighbors(m, P):
                key = (s, tuple(map(tuple, mm)))
                if key in tried: continue
                tried.add(key); Xg, Ug = R.guess_for(os_, mm, X, U)
                new_items.append((s, f'ls{rd}_{tg}', mm, os_)); new_probs.append((np.asarray(Ug)[:, B.lam_idx], os_.x0, Xg, Ug))
        if not new_items: break
        res += B.solve(new_probs, K=a.chunk_iters); items += new_items
        print(f'local search round {rd}: {len(new_items)} neighbors', flush=True)
    t_ls = time.perf_counter() - t
    t = time.perf_counter(); by = {}
    for (s, tag, m, os_), (X, U, cv, it) in zip(items, res):
        rep = INC.generic_report(os_, X, U); ok = bool(rep['feasible']); c = float(INC.cost(os_, X, U))
        by.setdefault(s, []).append(dict(tag=tag, modes=[''.join(map(str, m[:, g])) for g in range(m.shape[1])], feasible=ok,
                                         viol=float(rep['max_constraint_violation']), cost=c if ok else float('inf'), converged=cv, iters=it,
                                         cls=R.classify(os_, X, U) if ok else None, X=X, U=U))
    t_check = time.perf_counter() - t
    t_ip = 0.0
    if a.ipopt_top:   # re-solve each seed's top plans with IPOPT from the ALPAS solution (interior / central solution)
        t = time.perf_counter()
        from multiprocessing import get_context
        jobs = []
        for s, L in by.items():
            feas = sorted([r for r in L if r['feasible']], key=lambda r: r['cost']); seen = set(); k = 0
            for r in feas:
                key = tuple(r['modes'])
                if key in seen: continue
                seen.add(key); jobs.append((s, r)); k += 1
                if k >= a.top: break
        args = [(a.model, a.N, s, kw, np.stack([np.array([int(ch) for ch in g]) for g in r['modes']], 1), [(r['X'], r['U'])], 1500) for s, r in jobs]
        with get_context('spawn').Pool(a.workers) as pool: outs = pool.map(R.evaluate, args)
        n_ok = 0
        for (s, r), rr in zip(jobs, outs):
            if rr.get('feasible') and rr.get('X') is not None:
                r['X'], r['U'], r['cost'] = rr['X'], rr['U'], float(rr['cost']); r['ipopt'] = True; n_ok += 1
        t_ip = time.perf_counter() - t
        print(f'IPOPT re-solve of {len(jobs)} top plans: {n_ok} feasible, {t_ip:.1f}s', flush=True)
    for s, L in by.items():
        feas = sorted([r for r in L if r['feasible']], key=lambda r: r['cost']); top = []; seen = set()
        for r in feas:
            key = tuple(r['modes'])
            if key in seen: continue
            seen.add(key); top.append(r)
            if len(top) >= a.top: break
        out = dict(model=a.model, N=a.N, seed=s, kw=kw, solver='alpas-batched', K=a.K, n_base=len(L), base_feasible=len(feas), n_eval=len(L),
                   log=[{k: v for k, v in r.items() if k not in ('X', 'U')} for r in L], batch_size=len(items),
                   t_build=t_build, t_solve_batch=t_solve, t_local_search=t_ls, t_check=t_check, t_ipopt_top=t_ip, total_s=(t_build + t_solve + t_ls + t_check + t_ip) / len(by))
        if top:
            out.update(best_cost=top[0]['cost'], best_cls=top[0]['cls'], best_modes=top[0]['modes'], top_costs=[r['cost'] for r in top],
                       top_cls=[r['cls'] for r in top])
            np.savez_compressed(f'{a.out}_s{s}_plans.npz', X=np.stack([r['X'] for r in top]), U=np.stack([r['U'] for r in top]),
                                cost=np.array([r['cost'] for r in top]))
        open(f'{a.out}_s{s}.json', 'w').write(json.dumps(out, indent=1, default=float))
    print('RESULT', json.dumps(dict(problems=len(items), seeds=len(by), device=str(jax.devices()[0]), t_build=round(t_build, 1),
                                    t_solve_batch=round(t_solve, 1), t_local_search=round(t_ls, 1), t_ipopt_top=round(t_ip, 1), t_check=round(t_check, 1), total=round(time.perf_counter() - T0, 1),
                                    converged=int(sum(r[2] for r in res)), feasible=sum(r['feasible'] for L in by.values() for r in L),
                                    lift_held_seeds=sum(1 for L in by.values() if any(r['cls'] == 'LIFT-HELD' for r in L)),
                                    median_iters=float(np.median([r[3] for r in res])))), flush=True)


if __name__ == '__main__': main()
