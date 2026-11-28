import os, sys, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import closure as CL, bench_tasks as T, witnesses as W
from reloc_lms import LMS_KW
from simtools import sim_true
from mujodico.examples.methods import IppasLiftedMultipleShooting
from mujodico.trajopt._src import transcriptions as trx
t = T.TASKS['GripperCubeLift'](19); m = t.model
tr = IppasLiftedMultipleShooting(t, **LMS_KW).transcription
C = CL.Closure(t)
mmc = trx.mjx.put_model(m, impl='jax', contact_approximation=t.contact_approx, contact_smoothing=t.contact_smoothing)
_, cts = trx._extract_contact_indices(mmc); Gf = C.force_rows(cts)
nu = t.nu; ncf = tr.nw - nu; eps = tr.contact_smoothing * float(os.environ.get('FSIG', '1')); NRM = float(os.environ.get('NREF', '1'))
def N_of(x, u):
  return Gf @ (-tr.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps))
Nj = jax.jit(N_of)
sc = jax.jit(lambda x, u, beta: C.scores(x, 0.05, 0.0, N=N_of(x, u), beta=beta, nref_mult=NRM)[0][0])
print('N_ref (weight impulse):', np.asarray(C.Fw))
def show(tag, X, us, ks):
  for k in ks:
    x, u = jp.asarray(X[k]), jp.asarray(us[min(k, len(us) - 1)])
    print(f'{tag} k{k:2d}: N {np.round(np.asarray(Nj(x, u)), 3)}  s dist {float(sc(x, u, 0.0)):.2f}  hybrid {float(sc(x, u, 0.5)):.2f}  force {float(sc(x, u, 1.0)):.2f}')
us = W.WITNESS['GripperCubeLift'](t); X = sim_true(t, us)
show('witness', X, us, [0, 26, 29, 32, 40, 49])
P = '../results/closure/plans_e31/K03_GripperCubeLift_19.npz'; us2 = np.load(P)['us']; X2 = sim_true(t, us2)
show('juggle s19', X2, us2, [12, 18, 22, 23, 24, 26, 47])
f = lambda x, u: C.cost(x, 1.0, 0.05, 0.0, N=N_of(x, u), beta=0.5)
import sys as _s; _s.exit(0)
fn = jax.jit(jax.vmap(lambda x, u: (f(x, u), jax.grad(f, (0, 1))(x, u), jax.hessian(f, (0, 1))(x, u))))
Xb = jp.asarray(X[:50]); Ub = jp.asarray(us[:50])
tic = time.time(); out = jax.block_until_ready(fn(Xb, Ub)); print('compile+first', round(time.time() - tic, 1), 's')
tic = time.time(); out = jax.block_until_ready(fn(Xb, Ub)); print('value+grad+Hessian per knot', round((time.time() - tic) / 50 * 1e3, 2), 'ms; finite', bool(all(np.isfinite(np.asarray(l)).all() for l in jax.tree_util.tree_leaves(out))))
