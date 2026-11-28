import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import closure as CL
D = jp.asarray(CL.dirs3(26))
def s_of(ns, mu, mode):
  h = jp.stack([CL.cone_support(D, jp.asarray(n, float) / np.linalg.norm(n), mu) for n in ns], 1)
  H = jp.sum(0.1 * jax.nn.softplus(h / 0.1), 1)
  if mode == 'lse':
    q = 0.05 * jax.nn.softplus(-jax.scipy.special.logsumexp(-H / 0.05) / 0.05 * 0.05 / 0.05)
    q = 0.05 * jax.nn.softplus((-0.05 * jax.scipy.special.logsumexp(-H / 0.05)) / 0.05)
  else:
    q = -0.05 * (jax.scipy.special.logsumexp(-H / 0.05) - jp.log(26.0))
  return float(q / (q + 0.3))
for mode in ('mean', 'lse'):
  print(mode, ' '.join(f"{lab}={s_of(ns, 1.2, mode):.3f}" for lab, ns in
        (('one', [[1, 0, 0]]), ('two90', [[1, 0, 0], [0, 1, 0]]), ('opposed', [[1, 0, 0], [-1, 0, 0]]), ('opposed2x2', [[1, 0, 0], [1, 0, 0], [-1, 0, 0], [-1, 0, 0]]))))
import bench_tasks as T, witnesses as W
from simtools import sim_true
t = T.TASKS['GripperCubeLift'](0); X = sim_true(t, W.WITNESS['GripperCubeLift'](t))
for tier in ('A0', 'A1'):
  C = CL.Closure(t, tier=tier, softmin='lse'); f = jax.jit(lambda x: C.scores(x, 0.05)[0][0])
  print(tier, 'lse witness s(ell 5cm):', ' '.join(f"{float(f(jp.asarray(X[k]))):.2f}" for k in range(0, 51, 5)))
