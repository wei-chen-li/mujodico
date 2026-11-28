import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import closure as CL
from mujodico.examples import benchmark_ippas as B
names = ['FingersSphere2dRandomizedHardLong', 'FingersSphere2dRandomized', 'PushSphere2d', 'PushSphere2dHard', 'AllegroBallTableHard',
         'PushMultiSphere2d', 'PushBox2d', 'PushSquareKnobTable']
reg = getattr(B, 'TASKS', None) or {}
for n in names:
  try:
    cls = reg.get(n) if reg else None
    t = cls(0) if cls else B.make_task(n, 0)
  except Exception as e:
    try:
      t = B._task(n, 0)
    except Exception as e2:
      print(n, 'cannot build:', repr(e)[:120]); continue
  try:
    C = CL.Closure(t)
    s = [round(float(v), 3) for v in np.asarray(C.scores(jp.asarray(t.x_0), 0.05)[0])]
    print(n, 'objects', [o['name'] for o in C.O], 'robot geoms', [[t.model.geom(g).name or g for g in o['geoms']] for o in C.O], 'mu', [o['mu'] for o in C.O], 's(x0, ell 5cm)', s)
  except Exception as e:
    print(n, 'closure spec failed:', repr(e)[:200])
# analytic: one / two contacts at a = 1, mu = 0.5 and 1.0, 3D force directions
D = jp.asarray(CL.dirs3(26))
def s_of(ns, mu):
  h = jp.stack([CL.cone_support(D, jp.asarray(n, float) / np.linalg.norm(n), mu) for n in ns], 1)
  H = jp.sum(0.1 * jax.nn.softplus(h / 0.1), 1)
  q = -0.05 * (jax.scipy.special.logsumexp(-H / 0.05) - jp.log(26.0))
  return float(q / (q + 0.3))
for mu in (0.5, 1.0, 1.2):
  print(f'mu {mu}: 1 contact s={s_of([[1,0,0]], mu):.3f}  2 opposed s={s_of([[1,0,0],[-1,0,0]], mu):.3f}  '
        f'3 at 120deg in plane s={s_of([[1,0,0],[-0.5,0.866,0],[-0.5,-0.866,0]], mu):.3f}  2 at 90deg s={s_of([[1,0,0],[0,1,0]], mu):.3f}')
