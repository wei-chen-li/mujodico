"""E0-b: one chain build, IPM stopped at several iteration budgets; first moments saved per budget for rounding.
  python e0b.py --model spot:push_t --N 30 --iters 10,20,40,80 --out results/e0/e0b_push_t
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TAP = '/storage/ice1/5/3/gchou3/tap_sos_jax_paper'; sys.path[:0] = [TAP, HERE]
os.environ.setdefault('JAX_ENABLE_X64', '1'); os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import argparse, json, time
import numpy as np
from pop_root import get_model
ap = argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--N', type=int); ap.add_argument('--seed', type=int, default=-1)
ap.add_argument('--iters', default='10,20,40,80'); ap.add_argument('--out'); ap.add_argument('--kw', default='{}'); ap.add_argument('--cover', default='merged')
a = ap.parse_args()
from tap_sos_jax.ipm import build_chain
from tap_sos_jax.ipm_nt import solve_hsd, enable_compile_cache
from tap_sos_jax.sieve_sdp import sieve_reduce, facial_after
from bench_contact_fast3 import explicit_aliases, global_cover
from tap_sos_jax.clique import build_clique_structure
from acrobot_cuts import stage_moments, moment_dict
import incumbent as INC
enable_compile_cache()
o0 = get_model(a.model, a.N, a.seed, json.loads(a.kw)); o = explicit_aliases(o0) if a.cover == 'merged' else o0
t = time.perf_counter()
ch = build_chain(o, cliques=global_cover(o, build_clique_structure(o))) if a.cover == 'merged' else build_chain(o)
ch, _, _ = sieve_reduce(ch, log=None); ch, _ = facial_after(ch); setup = time.perf_counter() - t
rows = []
for it in map(int, a.iters.split(',')):
    opts = dict(max_iter=it, sep='primal', kkt_exact=True, dual_refine=2, basis='markowitz', prec='f64', switch_kres=1e-8, refine32=3,
                dual_refine_tol=.01, diag=False, cert_every=2, explicit_max=1200, cscale='auto')
    t = time.perf_counter(); r = solve_hsd(ch, **opts, verbose=False); w = time.perf_counter() - t
    mom = moment_dict(ch, stage_moments(ch, dict(dev=r['dev'], meta=r['meta']), r['state']))
    X, U = INC.round_moments(o, mom)
    np.savez_compressed(f'{a.out}_it{it}_round.npz', X_round=X, U_round=U)
    rec = dict(iters=it, status=r.get('status'), its=float(r.get('iterations', -1)), wall=w, solve_s=float(r.get('solve_s', -1)),
               lb=float(r['best_lb']) if r.get('best_lb') is not None else None, pobj=float(r.get('pobj', np.nan)), setup=setup)
    rows.append(rec); print('ROW', json.dumps(rec), flush=True)
open(a.out + '.json', 'w').write(json.dumps(rows, indent=1))
