"""REL for many seeds in one process: x0-pinned IPM (tap ipm_mpc.MPCSolver, cover 'auto'), built + compiled once,
retargeted per seed with set_x0. Needs a model whose seed enters only x0 (pop_models pinch_* are cube-relative).

  python pop_mroot.py --model pinch_lift --N 15 --seeds 0-19 --out results/e2/plN15     -> <out>_s<seed>_round.npz + <out>.jsonl
Each npz: X_round, U_round (first moments; homogeneous y / tau), ML (N, G, M), MM (N, G, G, M, M) mode moments.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'; sys.path[:0] = [TAP, HERE]
os.environ.setdefault('JAX_ENABLE_X64', '1'); os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import argparse, json, time
import numpy as np


def seeds_of(s):
    out = []
    for p in s.split(','):
        if '-' in p: a, b = p.split('-'); out += list(range(int(a), int(b) + 1))
        else: out.append(int(p))
    return out


def mode_moments(S, st, o):
    """ML, MM from the stage moment vectors (keys = sorted variable-id tuples)."""
    Y = S.stage_moments(st); tau = float(st['tau']); val = {}
    for y, mk in zip(Y, S.ch['mons']):
        for p, a in enumerate(mk):
            key = tuple(sorted(a))
            if len(key) <= 2 and key not in val: val[key] = y[p] / tau
    uid = np.asarray(S.ch['ids']['uid']); groups = o.meta['groups']; Gn = len(groups); M = len(groups[0][1])
    ML = np.full((o.N, Gn, M), np.nan); MM = np.full((o.N, Gn, Gn, M, M), np.nan)
    for k in range(o.N):
        for g, (_, ix) in enumerate(groups):
            for i, u in enumerate(ix):
                ML[k, g, i] = val.get((int(uid[k, u]),), np.nan) * o.uscale[u]
            for h, (_, jx) in enumerate(groups):
                for i, u in enumerate(ix):
                    for j, v in enumerate(jx):
                        MM[k, g, h, i, j] = val.get(tuple(sorted((int(uid[k, u]), int(uid[k, v])))), np.nan) * o.uscale[u] * o.uscale[v]
    return ML, MM


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True); ap.add_argument('--N', type=int, required=True); ap.add_argument('--seeds', required=True)
    ap.add_argument('--kw', default='{}'); ap.add_argument('--max-iter', type=int, default=80); ap.add_argument('--cover', default='auto')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t00 = time.perf_counter()
    import jax
    from pop_root import get_model
    from tap_sos_jax.ipm_mpc import MPCSolver, first_moments
    from tap_sos_jax.ipm_nt import enable_compile_cache
    from bench_ipm_smooth import OPTS
    import incumbent as INC
    enable_compile_cache()
    kw = json.loads(a.kw); seeds = seeds_of(a.seeds)
    o = get_model(a.model, a.N, seeds[0], kw)
    t = time.perf_counter(); S = MPCSolver(o, dict(OPTS, prec='f64', max_iter=a.max_iter), cover=a.cover); setup = time.perf_counter() - t
    print(f'setup {setup:.1f}s (build {S.build_s:.1f}, jit {S.jit_s:.1f})', flush=True)
    for s in seeds:
        os_ = get_model(a.model, a.N, s, kw)
        t = time.perf_counter(); S.set_x0(os_.x0); r = S.solve(); w = time.perf_counter() - t
        X, U = first_moments(S, r['state'])
        out = dict(X_round=X, U_round=U)
        rec = dict(model=a.model, N=a.N, seed=s, kw=kw, x0=np.asarray(os_.x0).tolist(), status=str(r.get('status')), its=int(r.get('iterations', -1)),
                   solve_wall=w, lb=float(r['best_lb']) if r.get('best_lb') is not None else None, setup_s=setup, gpu=str(jax.devices()[0]))
        if o.meta.get('groups'):
            ML, MM = mode_moments(S, r['state'], os_); out.update(ML=ML, MM=MM)
            rec['ml_nan'] = int(np.isnan(ML).sum()); rec['mm_nan'] = int(np.isnan(MM).sum())
        np.savez_compressed(f'{a.out}_s{s}_round.npz', **out)
        rep = INC.generic_report(os_, X, U); rec['round_viol'] = rep['max_constraint_violation']
        with open(a.out + '.jsonl', 'a') as fh: fh.write(json.dumps(rec, default=str) + '\n')
        print('ROW', json.dumps(rec, default=str), flush=True)
    print(f'total {time.perf_counter() - t00:.1f}s', flush=True)


if __name__ == '__main__': main()
