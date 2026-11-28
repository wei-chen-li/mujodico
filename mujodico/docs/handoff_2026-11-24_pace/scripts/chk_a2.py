import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-24_pace/scripts')
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-23_bench/scripts')
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, closure as CL
t = T.TASKS['GripperCubeLift'](0)
x0 = jp.asarray(t.x_0)
for tier in ['A1', 'A2']:
  C = CL.Closure(t, tier=tier)
  p, c, dist, xcl = C._geom(x0)
  print(tier, 'pads', np.round(np.asarray(p), 3), 'com', np.round(np.asarray(c), 3), 'dist', np.round(np.asarray(dist), 4))
  if xcl is not None: print(' xcl', np.round(np.asarray(xcl), 4), 'pfirst', np.asarray(C.pfirst))
  for g in [0.0, 1.0]:
    s, a = C.scores(x0, 0.05, g)
    gr = jax.grad(lambda xx: C.cost(xx, 1.0, 0.05, g))(x0)
    print('  g', g, 's', np.asarray(s), 'a', np.round(np.asarray(a), 3), '|grad|', float(jp.linalg.norm(gr)), 'nan', bool(jp.any(jp.isnan(gr))))
