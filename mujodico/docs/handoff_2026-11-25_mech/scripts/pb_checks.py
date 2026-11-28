"""Workstream B checks (HANDOFF_curvature_and_patience.md 5.2) on GripperCubeLift:
U-B3 judge untouched: true-law rollouts of the witness with the normal patch installed (judge marker -> package collider)
     vs the package collider, seeds 0-2: bit-identical?
U-B2 planning model with the patch: lifted dynamics f(x, [u, Phi_s(x, u)]) vs the transcription's true_step(x, u, s) along
     the witness (same normal in force law and force application; differences only where a non-contact constraint acts)
P-B1 witness under the normal-blurred SMOOTHED planning law, sig 1, 0.1, 0.01, 1e-3, modes true / normal (core) / ncyl
     (vaxis), seeds 3, 0, 8: metric and cube yaw drift
P-B2 push-fraction derivative: two pad spheres 3 mm in front of the cube's -y face, at x = +-s; push fraction
     |F1 n1 + F2 n2|_xy / (F1 + F2) with the tail law F = 0.16 / (gap + 0.7 mm); d pf / ds at s = 0.5, 1, 1.5 cm"""
import os, sys
import numpy as np
import mechlib as M
import jax, jax.numpy as jp
import round_patch as RP
import witnesses as W
from reloc_lms import LMS_KW
from simtools import metric
from mujodico.examples.methods import IppasLiftedMultipleShooting
from mujodico.mjx._src import collision_driver as CD
from mujodico.mjx._src.types import GeomType
K = (GeomType.SPHERE, GeomType.BOX); ORIG = CD._COLLISION_FUNC[K]
MODES = {'true': None, 'normal': dict(g=1.0, gj=0.0, scope='robot', mode='normal'),
         'ncyl': dict(g=1.0, gj=0.0, scope='robot', mode='ncyl')}
def install(mode):
  CD._COLLISION_FUNC[K] = ORIG if MODES[mode] is None else RP.make_collider(ORIG, MODES[mode])
name = 'GripperCubeLift'
part = sys.argv[1] if len(sys.argv) > 1 else 'all'

def yaw_of(q):
  return np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))

if part in ('all', 'ub3'):
  for s in range(3):
    t = M.T.TASKS[name](s); us = W.WITNESS[name](t)
    install('true'); X0 = np.asarray(IppasLiftedMultipleShooting(t).rollout(t.x_0, us, 0.0)[0])
    for mode in ('normal', 'ncyl'):
      install(mode); X1 = np.asarray(IppasLiftedMultipleShooting(t).rollout(t.x_0, us, 0.0)[0])
      print(f'U-B3 s{s} {mode}: max |X_patch - X_package| = {np.abs(X1 - X0).max():.1e}  bit-identical {bool(np.array_equal(X1, X0))}  metric {metric(t, X0[-1]):.4f}', flush=True)
    install('true')

if part in ('all', 'ub2', 'pb1'):
  for mode in ([os.environ['PB_MODE']] if os.environ.get('PB_MODE') else ('true', 'normal', 'ncyl')):
    install(mode)
    for s in (3, 0, 8):
      t = M.T.TASKS[name](s); us = jp.asarray(W.WITNESS[name](t)); m = t.model
      lms = IppasLiftedMultipleShooting(t, **LMS_KW); tr = lms.transcription; nu = m.nu; ncf = tr.nw - nu
      base = float(tr.contact_smoothing)
      law = lambda x, u, e: -tr.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, e)
      f = tr.dynamics
      @jax.jit
      def roll(e):
        def st(x, u):
          c = law(x, u, e); xn = f(x, jp.concatenate([u, c])); xt = f.true_step(x, u, e)[0]
          return xn, (xn, jp.max(jp.abs(xn - xt)))
        _, (X, d) = jax.lax.scan(st, jp.asarray(t.x_0), us)
        return jp.concatenate([jp.asarray(t.x_0)[None], X]), d
      a = int(m.jnt_qposadr[m.joint('cubeA').id]); y0 = yaw_of(np.asarray(t.x_0)[a + 3:a + 7])
      wy = int(m.jnt_qposadr[m.joint('wrz').id]) if 'wrz' in [m.joint(j).name for j in range(m.njnt)] else None
      out = []
      for sig in (1.0, 0.1, 0.01, 1e-3):
        X, d = roll(jp.asarray(base * sig)); X = np.asarray(X); d = np.asarray(d)
        out.append(f'sig {sig:g}: metric {metric(t, X[-1]):.4f} yaw drift {yaw_of(X[-1, a + 3:a + 7]) - y0:+6.1f} deg, '
                   f'|f(x,Phi) - true_step| max {d.max():.1e} (stages > 1e-9: {(d > 1e-9).sum()})')
      print(f'P-B1/U-B2 {mode:6s} s{s} (cube yaw {y0:+.1f} deg): ' + ' | '.join(out), flush=True)
  install('true')

if part in ('all', 'pb2'):
  import types
  t = M.T.TASKS[name](0); m = t.model
  sr = float(m.geom_size[m.geom('pad0').id, 0]); bh = jp.asarray(m.geom_size[m.geom('cubeA').id, :3] if 'cubeA' in [m.geom(i).name for i in range(m.ngeom)] else [0.025] * 3)
  print('P-B2 pad radius', sr, 'box half sizes', np.asarray(bh))
  def get(cfg):
    if cfg is None:
      from mujodico.mjx._src import collision_primitive as CP
      from mujodico.mjx._src import math as mmath
      return lambda sp, bp, bm, gg: (lambda r: (r[0], r[1], mmath.make_frame(r[2])))(CP._sphere_box(sp, sr, bp, bm, bh, jp.min(bh) * 0.001))
    col = RP.make_collider(None, cfg)
    one = [c.cell_contents for c in col.__closure__ if isinstance(c.cell_contents, types.FunctionType) and c.cell_contents.__name__ == 'one'][0]
    return lambda sp, bp, bm, gg: one(sp, sr, bp, bm, bh, gg)
  F = lambda gap: 0.16 / (gap + 0.0007)
  for mode in ('true', 'normal', 'ncyl'):
    one = get(MODES[mode]); bp = jp.zeros(3); bm = jp.eye(3)
    def pf(s):
      tot = jp.zeros(3); fs = 0.0
      for sx in (1.0, -1.0):
        sp = jp.asarray([sx * s, 0.0, 0.0]) + jp.asarray([0.0, -(float(bh[1]) + 0.003 + sr), 0.0])
        d, pos, fr = one(sp, bp, bm, 1.0)
        fi = F(d); tot = tot + fi * fr[0]; fs = fs + fi
      return jp.sqrt(tot[0] ** 2 + tot[1] ** 2) / fs
    g = jax.grad(pf)
    print(f'P-B2 {mode:6s}: ' + ' | '.join(f's {1e2 * s:.1f} cm: pf {float(pf(s)):.3f} dpf/ds {float(g(s)):+.2f} /m' for s in (0.005, 0.01, 0.015, 0.02)), flush=True)
