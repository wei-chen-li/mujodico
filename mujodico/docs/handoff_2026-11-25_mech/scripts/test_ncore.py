"""U-B1 for core mode (HANDOFF_curvature_and_patience.md 5.2): ROUND_MODE=normal (g 1) and ncore (W 0.5, 1, 2) on a cube
and on a bar: gap and contact point identical to the package collider, frames orthonormal, finite normal Jacobians;
ncore W=1 normal == 'normal' g=1 normal; ncore W->0 == true normal."""
import types
import numpy as np
import mechlib as M  # noqa: path setup
import jax, jax.numpy as jp
import round_patch as RP
from mujodico.mjx._src import collision_primitive as CP
sr = 0.006
def get(mode, bh):
  col = RP.make_collider(None, dict(g=1.0, gj=0.0, scope='robot', mode=mode))
  one = [c.cell_contents for c in col.__closure__ if isinstance(c.cell_contents, types.FunctionType) and c.cell_contents.__name__ == 'one'][0]
  return jax.jit(lambda sp, bp, bm, gg: one(sp, sr, bp, bm, jp.asarray(bh), gg))
for shape, bh in (('cube', np.array([0.025, 0.025, 0.025])), ('bar', np.array([0.01, 0.01, 0.08]))):
  fN = get('normal', bh); fC = get('ncore', bh)
  box = jax.jit(lambda sp, bp, bm: CP._sphere_box(sp, sr, bp, bm, jp.asarray(bh), 0.001 * float(bh.min())))
  rng = np.random.default_rng(1)
  E = dict(); nonfin = 0
  def up(k, v): E[k] = max(E.get(k, 0.0), float(v))
  for i in range(600):
    sp = rng.uniform(-0.12, 0.12, 3); bp = rng.uniform(-0.02, 0.02, 3)
    a = rng.uniform(-np.pi, np.pi); bm = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    args = (jp.asarray(sp), jp.asarray(bp), jp.asarray(bm))
    d0, p0, n0 = box(*args)
    for mode, f, W in (('normal', fN, 1.0), ('ncore', fC, 0.5), ('ncore', fC, 1.0), ('ncore', fC, 2.0)):
      d, pos, fr = f(*args, W)
      fr = np.asarray(fr)
      if mode == 'ncore' or True:
        up(f'{mode}{W} gap', abs(float(d - d0))); up(f'{mode}{W} point', np.abs(np.asarray(pos) - np.asarray(p0)).max())
      up(f'{mode}{W} orth', np.abs(fr @ fr.T - np.eye(3)).max())
      g = jax.jacfwd(lambda s_: f(s_, args[1], args[2], W)[2][0])(args[0])
      nonfin += not bool(jp.all(jp.isfinite(g)))
    _, _, frN = fN(*args, 1.0); _, _, frC = fC(*args, 1.0); _, _, frz = fC(*args, 1e-9)
    p = bm.T @ (sp - bp); core = bh - bh.min()
    if np.any(np.abs(p) > core):   # outside the core: ncore W=1 == normal g=1
      up('ncore1 vs normal1 normal', np.abs(np.asarray(frC)[0] - np.asarray(frN)[0]).max())
    up('ncore W->0 vs true normal', np.abs(np.asarray(frz)[0] - np.asarray(n0)).max())
  print(shape, ' | '.join(f'{k} {v:.1e}' for k, v in E.items()), '| non-finite normal Jacobians', nonfin, flush=True)
