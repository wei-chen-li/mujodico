"""REL: IPM root of an R2P model (paper_runs/contact_root.py generalized: model object, early stop, mode moments).

  python pop_root.py --model pinch_lift --N 15 --seed 3 --cover merged --max-iter 80 --out results/e2/pl_N15_s3
--model is a pop_models name, or spot:<push_t|push_box|push_bot> for the tap SPOT models.
Writes <out>.json (lb, timings, sizes) and <out>_round.npz: X_round, U_round (first moments), and for models with
mode groups ML (N, G, M) first moments of every group's modes and MM (N, G, G, M, M) second moments between groups.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'
sys.path[:0] = [TAP, HERE]
os.environ.setdefault('JAX_ENABLE_X64', '1'); os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import argparse, json, time
from pathlib import Path
import numpy as np


def get_model(name, N, seed, kw=None):
    kw = kw or {}
    if name.startswith('spot:'):
        from tap_sos_jax.strom import make_model
        return make_model(name[5:], N, seed, **kw)
    import pop_models as PM
    return PM.make(name, N, seed, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True); ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--seed', type=int, default=-1); ap.add_argument('--cover', default='merged', choices=['merged', 'default'])
    ap.add_argument('--max-iter', type=int, default=80); ap.add_argument('--out', required=True)
    ap.add_argument('--kw', default='{}', help='json model kwargs')
    ap.add_argument('--prec', default='f64')
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t00 = time.perf_counter()
    import jax
    from tap_sos_jax.ipm import build_chain
    from tap_sos_jax.ipm_nt import solve_hsd, enable_compile_cache
    from tap_sos_jax.sieve_sdp import sieve_reduce, facial_after
    from bench_contact_fast3 import explicit_aliases, global_cover
    from tap_sos_jax.clique import build_clique_structure
    from tap_sos_jax.clique_sos import pop
    from acrobot_cuts import stage_moments, moment_dict
    import incumbent as INC
    enable_compile_cache()
    kw = json.loads(a.kw)
    o0 = get_model(a.model, a.N, a.seed, kw); o = explicit_aliases(o0) if a.cover == 'merged' else o0
    rec = dict(model=a.model, N=a.N, seed=a.seed, cover=a.cover, kw=kw, max_iter=a.max_iter, x0=np.asarray(o.x0).tolist(),
               gpu=str(jax.devices()[0]), nx=o.nx, nu=o.nu, import_s=time.perf_counter() - t00)
    t = time.perf_counter()
    if a.cover == 'merged':
        cv = global_cover(o, build_clique_structure(o)); ch = build_chain(o, cliques=cv)
        rec['clique_sizes'] = sorted({len(c) for c in cv}, reverse=True); rec['n_cliques'] = len(cv)
    else: ch = build_chain(o)
    rec['build_s'] = time.perf_counter() - t
    t = time.perf_counter(); ch, _, dims = sieve_reduce(ch, log=None); ch, fd = facial_after(ch); rec['sieve_facial_s'] = time.perf_counter() - t
    options = dict(max_iter=a.max_iter, sep='primal', kkt_exact=True, dual_refine=2, basis='markowitz', prec=a.prec, switch_kres=1e-8,
                   refine32=3, dual_refine_tol=.01, diag=False, cert_every=2, explicit_max=1200, cscale='auto')
    t = time.perf_counter(); r = solve_hsd(ch, **options, verbose=False); rec['ipm_wall_s'] = time.perf_counter() - t
    rec.update({k: (float(r[k]) if isinstance(r[k], (int, float, np.floating)) else r[k])
                for k in ('status', 'iterations', 'setup_s', 'jit_s', 'solve_s', 'pobj', 'dobj') if k in r})
    rec['lb'] = float(r['best_lb']) if r.get('best_lb') is not None else None
    t = time.perf_counter()
    try:
        mom = moment_dict(ch, stage_moments(ch, dict(dev=r['dev'], meta=r['meta']), r['state']))
        X, U = INC.round_moments(o, mom); rec['round_s'] = time.perf_counter() - t
        out = dict(X_round=np.asarray(X), U_round=np.asarray(U))
        groups = (o.meta or {}).get('groups')
        if groups:
            uid = pop(o)[3]['uid']; Gn = len(groups); M = len(groups[0][1])
            ML = np.zeros((o.N, Gn, M)); MM = np.full((o.N, Gn, Gn, M, M), np.nan)
            for k in range(o.N):
                for g, (_, ix) in enumerate(groups):
                    for i, u in enumerate(ix): ML[k, g, i] = mom.get((int(uid[k, u]),), np.nan)
                    for h, (_, jx) in enumerate(groups):
                        for i, u in enumerate(ix):
                            for j, v in enumerate(jx):
                                key = tuple(sorted((int(uid[k, u]), int(uid[k, v]))))
                                MM[k, g, h, i, j] = mom.get(key, np.nan)
            out.update(ML=ML, MM=MM)
            rec['mm_missing'] = int(np.isnan(MM).sum())
        sp = INC.moment_spread(o, mom); rec['max_var'], rec['mean_var'] = sp[0], sp[1]
        np.savez_compressed(a.out + '_round.npz', **out)
        rep = INC.generic_report(o0, np.asarray(X), np.asarray(U))
        rec['round_feasible'] = bool(rep['feasible']); rec['round_viol'] = rep['max_constraint_violation']
        rec['round_cost'] = INC.cost(o0, np.asarray(X), np.asarray(U))
    except Exception as e:
        import traceback; traceback.print_exc()
        rec['round_error'] = f'{type(e).__name__}: {str(e)[:300]}'
    rec['total_s'] = time.perf_counter() - t00
    Path(a.out + '.json').write_text(json.dumps(rec, indent=1, default=str))
    print('RESULT', json.dumps(rec, default=str), flush=True)


if __name__ == '__main__': main()
