"""Outer dome (round_patch ROUND_MODE=dome): step 1 unit tests and step 2 go/no-go probes (2026-11-25).
units   : contains the true box; exact on the side faces below the blend; dome apex at h_z + rd; finite derivatives;
          lifted = true_step in the domed planning model; judge untouched with ROUND_GJ 0; witness (P-A1) in the domed model
deflect : symmetric scripted descents, jaw half-opening q = h + delta (delta < 0: pads land on the top), sharp cube vs domed
          cube vs capsule; outcome straddle (both pads beside the object, below its true top) / on top / tipped
replay  : stored cube smoothness misses (JK) rolled in the domed law vs the sharp law: where the first pad contact is
          (dome = above the true top face, side) and the cube tilt in the 0.5 s after it
usage: dome_probe.py units | deflect <out.jsonl> [g] | replay <plan_dir> <out.jsonl> [g]"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
import numpy as np, jax, jax.numpy as jp, mujoco, types
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, witnesses as W, round_patch as RP
from simtools import metric, keyframes
from reloc_lms import LMS_KW
from mujodico.mjx._src import collision_driver as CD, collision_primitive as CP
from mujodico.mjx._src.types import GeomType
from mujodico.examples.methods import IppasLiftedMultipleShooting
K = (GeomType.SPHERE, GeomType.BOX); ORIG = CD._COLLISION_FUNC[K]
PR = 0.006


def install(g=0.0, gj=0.0, mode='dome'):
  CD._COLLISION_FUNC[K] = ORIG if (g <= 0 and gj <= 0) else RP.make_collider(ORIG, dict(g=g, gj=gj, scope='robot', mode=mode))


def one_fn(g=1.0):
  col = RP.make_collider(ORIG, dict(g=g, gj=g, scope='all', mode='dome'))
  return [c.cell_contents for c in col.__closure__ if isinstance(c.cell_contents, types.FunctionType) and c.cell_contents.__name__ == 'one'][0]


def sdf_dome_np(pl, h, g):   # numpy copy for the probes (checked against the collider in units)
  rd = min(h[0], h[1]) * g; q = np.abs(pl) - h; qo = np.maximum(q, 0)
  db = np.linalg.norm(qo) + min(q.max(), 0.0); ds = np.linalg.norm(pl - np.array([0, 0, h[2]])) - rd
  k = max(RP.DOME_K * rd, 1e-6); hh = np.clip(0.5 + 0.5 * (ds - db) / k, 0, 1)
  return ds * (1 - hh) + db * hh - k * hh * (1 - hh)


def sdf_box_np(pl, h):
  q = np.abs(pl) - h; return np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0.0)


def units():
  rng = np.random.default_rng(3); h = np.array([0.025, 0.025, 0.025]); one = one_fn(1.0)
  P = rng.normal(0, 0.04, (3000, 3)) + np.array([0, 0, 0.01])
  dd = np.asarray(jax.vmap(lambda p: one(jp.asarray(p), PR, jp.zeros(3), jp.eye(3), jp.asarray(h), 1.0)[0])(jp.asarray(P))) + PR
  db = np.array([sdf_box_np(p, h) for p in P]); dn = np.array([sdf_dome_np(p, h, 1.0) for p in P])
  print('collider vs numpy SDF max err', np.abs(dd - dn).max())
  print('contains the true box (dome SDF <= box SDF): violations', int((dn > db + 1e-12).sum()), 'of', len(P))
  k = RP.DOME_K * 0.025
  side = (np.abs(P[:, 2]) < 0.025 - k - 0.025 * 0) & (P[:, 2] < 0.025 - 1.5 * k)
  print('exact below the blend zone (z < h - 1.5k): max |dome - box|', np.abs(dn - db)[side].max(), 'n', int(side.sum()))
  zz = np.linspace(0.025, 0.06, 3501); apex = zz[np.argmin([abs(sdf_dome_np(np.array([0, 0, z]), h, 1.0)) for z in zz])]
  print('apex height above the box centre (expect 0.05):', round(float(apex), 4))
  side_top = [sdf_dome_np(np.array([0.025 + e, 0, 0.025 - 0.002]), h, 1.0) for e in (0.0,)]
  print('outward bulge of the face 2 mm below the top edge (mm):', round(-side_top[0] * 1e3, 2))
  f = lambda p: one(p, PR, jp.zeros(3), jp.eye(3), jp.asarray(h), 1.0)[0]
  Pc = jp.asarray(np.concatenate([P[:600], rng.uniform(-0.02, 0.02, (100, 3))]))
  gr = jax.vmap(jax.grad(f))(Pc); He = jax.vmap(jax.hessian(f))(Pc)
  print('non-finite grad/hess', int((~np.isfinite(np.asarray(gr))).any(1).sum() + (~np.isfinite(np.asarray(He))).any((1, 2)).sum()))
  task = T.TASKS['GripperCubeLift'](0); us = W.WITNESS['GripperCubeLift'](task)
  install(1.0, 0.0)
  lms = IppasLiftedMultipleShooting(task, **LMS_KW); tr = lms.transcription; nu = task.nu
  for mult in (1.0, 1e-3):
    Xs, _ = lms.rollout(task.x_0, us, mult); eps = jp.asarray(tr.contact_smoothing * mult)
    def both(x, u):
      cf = -tr.stage_equality(x, jp.concatenate([u, jp.zeros(tr.nw - nu)]), None, eps)
      return tr.dynamics(x, jp.concatenate([u, cf])), tr.true_step(x, u, eps)[0]
    a1, a2 = jax.jit(jax.vmap(both))(jp.asarray(Xs[:-1]), jp.asarray(us))
    print(f'U-A5 dome mult {mult:g}: max|lifted - true_step|', float(jp.max(jp.abs(a1 - a2))))
  Xj = IppasLiftedMultipleShooting(task).rollout(task.x_0, us, 0.0)[0]
  install(); Xj0 = IppasLiftedMultipleShooting(task).rollout(task.x_0, us, 0.0)[0]
  print('judge with ROUND_GJ 0: max|diff| vs sharp', float(np.abs(Xj - Xj0).max()))
  for g in (0.5, 1.0):
    install(g, 0.0)
    for s in range(3):
      t = T.TASKS['GripperCubeLift'](s); lm = IppasLiftedMultipleShooting(t, **LMS_KW); u = W.WITNESS['GripperCubeLift'](t)
      print('P-A1 dome g', g, 's', s, {f'm{mu:g}': round(metric(t, lm.rollout(t.x_0, u, mu)[0][-1]), 5) for mu in (1.0, 0.1, 0.01, 1e-3)}, flush=True)
  install()


def judge_roll(task, us, g):
  install(0.0, g) if g > 0 else install()
  X = IppasLiftedMultipleShooting(task).rollout(task.x_0, us, 0.0)[0]
  install(); return np.asarray(X)


def tilt(q):
  w, x, y, z = q; return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))


def yaw(q):
  w, x, y, z = q; return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def deflect(out, g):
  cases = [('GripperCubeLift', 0.0, 'cube sharp'), ('GripperCubeLift', g, f'cube dome g{g:g}'), ('GripperCapsuleLift', 0.0, 'capsule')]
  for name, gg, tag in cases:
    for s in range(3):
      for delta in (-0.015, -0.010, -0.006, -0.003, 0.0, 0.003):
        t = T.TASKS[name](s); m = t.model; qa = m.jnt_qposadr[m.joint('cubeA').id]
        pa = t.x_0[qa:qa + 3]; ya = yaw(t.x_0[qa + 3:qa + 7])
        if 'Capsule' in name: ya = 0.0; half = T.CAP_R; zc = T.CAP_R + T.CAP_HL; top = 2 * zc
        else: ya = (ya + np.pi / 4) % (np.pi / 2) - np.pi / 4; half = T.CUBE_H; zc = T.CUBE_H; top = 2 * T.CUBE_H
        q = half + delta; zg = zc + 0.035
        kf = [(0.5, dict(a_wx=pa[0], a_wy=pa[1], a_wrz=ya, a_grip=q)), (1.7, dict(a_wz=zg)), (2.45, {})]
        X = judge_roll(t, keyframes(t, kf), gg)
        d = mujoco.MjData(m); d.qpos[:] = X[-1, :m.nq]; mujoco.mj_kinematics(m, d)
        R = d.xmat[m.body('cubeA').id].reshape(3, 3); c = d.xpos[m.body('cubeA').id]
        pads = [m.geom(n).id for n in ('pad0', 'pad1', 'padr0', 'padr1')]
        loc = [R.T @ (d.geom_xpos[i] - c) for i in pads]
        beside = all(abs(l[1]) >= half + PR - 0.003 and abs(l[0]) < half + 0.01 for l in loc) and \
                 (loc[0][1] * loc[2][1] < 0)
        low = all(l[2] < (top - zc) - 0.003 for l in loc[1::2])   # lower pad spheres below the true top
        tmax = max(tilt(x[qa + 3:qa + 7]) for x in X)
        res = 'straddle' if (beside and low and tmax < 15) else ('tipped' if tmax >= 15 else ('on-top' if not low else 'other'))
        row = dict(case=tag, seed=s, delta_mm=delta * 1e3, result=res, max_tilt=round(tmax, 1),
                   jaw=round(float(X[-1, m.jnt_qposadr[m.joint('jl').id]]), 4), wz=round(float(X[-1, m.jnt_qposadr[m.joint('wz').id]]), 4),
                   cube_dxy_mm=round(float(np.linalg.norm(X[-1, qa:qa + 2] - X[0, qa:qa + 2])) * 1e3, 1))
        print(json.dumps(row), flush=True)
        with open(out, 'a') as fh: fh.write(json.dumps(row) + '\n')


def replay(D, out, g):
  for s in range(20):
    p = os.path.join(D, f'JK_GripperCubeLift_{s}.npz')
    if not os.path.exists(p): continue
    t = T.TASKS['GripperCubeLift'](s); m = t.model; us = np.load(p)['us']
    qa = m.jnt_qposadr[m.joint('cubeA').id]; h = np.array([T.CUBE_H] * 3)
    pads = [m.geom(n).id for n in ('pad0', 'pad1', 'padr0', 'padr1')]
    row = dict(seed=s)
    for tag, gg in (('sharp', 0.0), ('dome', g)):
      X = judge_roll(t, us, gg); d = mujoco.MjData(m); kt = None; where = None
      for k in range(len(X)):
        d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
        R = d.xmat[m.body('cubeA').id].reshape(3, 3); c = d.xpos[m.body('cubeA').id]
        for i in pads:
          pl = R.T @ (d.geom_xpos[i] - c)
          sd = (sdf_dome_np(pl, h, gg) if gg > 0 else sdf_box_np(pl, h)) - PR
          if sd < 0.001:
            kt = k; where = 'top/dome' if pl[2] > h[2] - 0.002 else 'side'; zrel = float(pl[2]); break
        if kt is not None: break
      k2 = min((kt or 0) + 10, len(X) - 1)
      row[tag] = dict(metric=round(metric(t, X[-1]), 4), k_touch=kt, where=where, z_rel_mm=None if kt is None else round(zrel * 1e3, 1),
                      tilt_after=None if kt is None else round(max(tilt(x[qa + 3:qa + 7]) for x in X[kt:k2 + 1]), 1),
                      max_tilt=round(max(tilt(x[qa + 3:qa + 7]) for x in X), 1))
    print(json.dumps(row), flush=True)
    with open(out, 'a') as fh: fh.write(json.dumps(row) + '\n')


if __name__ == '__main__':
  c = sys.argv[1]
  if c == 'units': units()
  elif c == 'deflect': deflect(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.0)
  elif c == 'replay': replay(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 1.0)
