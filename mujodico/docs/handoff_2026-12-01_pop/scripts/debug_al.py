import os, sys, json, dataclasses
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/storage/ice1/5/3/gchou3/tap_sos_jax_paper')
os.environ.setdefault('JAX_ENABLE_X64', '1')
import numpy as np, jax, jax.numpy as jp
import pop_round_alpas as PA, pop_round as R
from pop_root import get_model
from tap_sos_jax import alpas_fast
o = get_model('pinch_lift', 15, 0, {"dmax": 0.03, "pad_dz": 0.02})
B = PA.BatchedAL(o, alpas_fast.Options(max_iters=600, hess=os.environ.get('HESS', 'auto')))
z = np.load('results/e2/ts_A_s0_round.npz'); P = R.probs(o, z['U_round'])
C, _, _ = R.markov_candidates(o, P, np.random.default_rng(0), 2); tag, m = list(C.items())[0]
Xg, Ug = R.guess_for(o, m, z['X_round'], z['U_round']); lam = np.asarray(Ug)[:, B.lam_idx]
p = {'lam': jp.asarray(lam)}; zx = jp.asarray(Xg / o.xscale); zu = jp.asarray(np.asarray(Ug)[:, B.free_idx] / np.asarray(o.uscale)[B.free_idx])
s = B.solver
for k in (0, 7, 14):
    g = s.g(zx[k], zu[k], zx[k + 1], k, p); h = s.h(zx[k], zu[k], zx[k + 1], k, p); l = s.l(zx[k], zu[k], zx[k + 1], k, p)
    print('stage', k, 'g finite', bool(jp.isfinite(g).all()), 'h finite', bool(jp.isfinite(h).all()), 'l', float(l), 'max|g|', float(jp.abs(g).max()), 'max h', float(h.max()))
print('guess finite', bool(np.isfinite(Xg).all() and np.isfinite(Ug).all()))
for par, hs, reg in ((False, 'gn', 0.0), (False, 'gn', 1e-8), (False, 'gn', 1e-6), (True, 'gn', 1e-6), (False, 'exact', 1e-6), (False, 'auto', 1e-6)):
    opt = dataclasses.replace(B.opt, max_iters=200, parallel=par, hess=hs, reg=reg)
    r = s.solve(p, zx[0], B.cls, zx, zu, None, None, None, opt)
    print('par', par, hs, 'reg', reg, {k: float(np.asarray(r[k])) for k in ('f', 'pinf', 'dinf', 'mu', 'iters', 'converged')})
