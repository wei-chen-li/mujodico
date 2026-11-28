"""Unit checks of ROUND_MODE=ocyl (outer cylinder): numpy SDF agreement, containment of the true box, finite derivatives."""
import os, sys
os.environ['ROUND_MODE'] = 'ocyl'; os.environ['ROUND_G'] = '1'
import numpy as np
import mechlib as M
import jax, jax.numpy as jp
import round_patch as RP
from mujodico.mjx._src import collision_primitive as CP
cfg = dict(g=1.0, gj=0.0, scope='robot', mode='ocyl')
col = RP.make_collider(None, cfg)
# reach the per-pair function through a tiny re-implementation: call the closure via a fake vmap input
import types
one = [c.cell_contents for c in col.__closure__ if isinstance(c.cell_contents, types.FunctionType) and c.cell_contents.__name__ == 'one'][0]
rng = np.random.default_rng(0); bh = np.array([0.025, 0.025, 0.025]); sr = 0.006
f = jax.jit(lambda sp, bp, bm: one(sp, sr, bp, bm, jp.asarray(bh), 1.0))
box = jax.jit(lambda sp, bp, bm: CP._sphere_box(sp, sr, bp, bm, jp.asarray(bh), 0.001 * 0.025))
R = np.hypot(0.025, 0.025); worst = 0; inside = 0; nonfin = 0
for i in range(2000):
  sp = rng.uniform(-0.1, 0.1, 3); bp = rng.uniform(-0.02, 0.02, 3)
  a = rng.uniform(-np.pi, np.pi); bm = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
  d, pos, fr = f(jp.asarray(sp), jp.asarray(bp), jp.asarray(bm))
  p = bm.T @ (sp - bp); sxy = np.hypot(p[0], p[1]) - R; sz = abs(p[2]) - 0.025
  ref = (np.hypot(sxy, sz) if (sxy > 0 and sz > 0) else max(sxy, sz)) - sr
  worst = max(worst, abs(float(d) - ref))
  db = float(box(jp.asarray(sp), jp.asarray(bp), jp.asarray(bm))[0])
  inside += float(d) > db + 1e-9          # outer shape must never be farther than the true box
  g = jax.grad(lambda s_: f(s_, jp.asarray(bp), jp.asarray(bm))[0])(jp.asarray(sp))
  nonfin += not bool(jp.all(jp.isfinite(g)))
print('max |dist - numpy SDF|', worst, '| points where the cylinder is farther than the true box:', inside, '| non-finite grads:', nonfin)
