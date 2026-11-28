"""Unit tests + probe P-A1 for round_patch (HANDOFF_model_homotopy.md 4.4, 4.5).  CPU, minutes.
usage: JAX_PLATFORMS=cpu IPPAS_EXPORT='' python test_round.py [units|pa1|ua4 <out.npz>] """
import os, sys, time, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts')
SC = os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts')
sys.path.insert(0, HERE); sys.path.insert(0, BENCH); sys.path.insert(0, SC)
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, witnesses as W, round_patch as RP
from simtools import metric
from reloc_lms import LMS_KW
from mujodico import mjx
from mujodico.mjx._src import collision_driver as CD, collision_primitive as CP
from mujodico.mjx._src.types import GeomType
from mujodico.examples.methods import IppasLiftedMultipleShooting

K = (GeomType.SPHERE, GeomType.BOX)
ORIG = CD._COLLISION_FUNC[K]


def install(g=0.0, gj=0.0, scope='robot', mode='in'):
  if g <= 0 and gj <= 0:
    CD._COLLISION_FUNC[K] = ORIG
  else:
    CD._COLLISION_FUNC[K] = RP.make_collider(ORIG, dict(g=g, gj=gj, scope=scope, mode=mode))


def contact_fn(task, ffm):
  m = mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=0.0)
  m = m.replace(opt=m.opt.replace(_impl=m.opt._impl.replace(contact_far_field_margin=float(ffm))))
  d0 = mjx.make_data(m, impl=m.impl)
  nq = m.nq
  def f(x):
    d = d0.replace(qpos=x[:nq], qvel=x[nq:nq + m.nv])
    d = mjx.kinematics(m, d)
    d = mjx.collision(m, d)
    c = d._impl.contact
    return c.dist, c.pos, c.frame, c.geom
  return jax.jit(f)


def states(task, n, rng):
  """witness true-law states + random wrist/jaw/cube offsets (pads near and around the cube)"""
  from simtools import sim_true
  X = sim_true(task, W.WITNESS['GripperCubeLift'](task))
  m = task.model
  w = T._qpos_adr(m, 'wx'); a = T._qpos_adr(m, 'cubeA'); jl = T._qpos_adr(m, 'jl'); jr = T._qpos_adr(m, 'jr')
  out = []
  for i in range(n):
    x = X[rng.integers(len(X))].copy()
    x[w:w + 3] += rng.normal(0, 0.02, 3); x[w + 5] += rng.normal(0, 0.5)
    x[jl] = rng.uniform(0, 0.05); x[jr] = rng.uniform(0, 0.05)
    if i % 2:   # put the wrist right at the cube
      x[w:w + 2] = x[a:a + 2] + rng.normal(0, 0.015, 2); x[w + 2] = x[a + 2] + 0.035 + rng.normal(0, 0.01)
    out.append(x)
  return np.array(out)


def robot_pairs(task, geom):
  mask = RP.robot_geom_mask(task.model)
  return mask[np.asarray(geom)[:, 0]]


def units():
  rng = np.random.default_rng(0)
  task = T.TASKS['GripperCubeLift'](0); m = task.model
  X = states(task, 1000, rng)
  res = {}
  # U-A1: g = 0.001 (scope all) against the package collider, planning-type model
  install(); f0 = jax.vmap(contact_fn(task, 0.01)); d0, p0, fr0, g0 = f0(jp.asarray(X))
  install(0.001, 0.001, 'all'); f1 = jax.vmap(contact_fn(task, 0.01)); d1, p1, fr1, _ = f1(jp.asarray(X))
  res['U-A1 max|d|,|p|,|frame|'] = [float(jp.max(jp.abs(d1 - d0))), float(jp.max(jp.abs(p1 - p0))), float(jp.max(jp.abs(fr1 - fr0)))]
  # U-A2: g = 1, cube: dist = |p - c| - h - r_s for robot-sphere vs cube A pairs
  install(1.0, 0.0, 'robot'); f2 = jax.vmap(contact_fn(task, 0.01)); d2, p2, fr2, _ = f2(jp.asarray(X))
  geom = np.asarray(g0[0]); rob = robot_pairs(task, geom)
  types = [(GeomType(m.geom_type[a]), GeomType(m.geom_type[b])) for a, b in geom]
  sb = np.array([t == K for t in types]); cubeA = m.geom('cubeA').id
  sel = np.where(rob & sb & (geom[:, 1] == cubeA))[0]
  h = float(m.geom_size[cubeA, 0])
  errs = []
  # positions: geom_xpos from kinematics
  mm = mjx.put_model(m, impl='jax'); dd = mjx.make_data(mm, impl=mm.impl)
  kin = jax.jit(jax.vmap(lambda x: mjx.kinematics(mm, dd.replace(qpos=x[:m.nq])).geom_xpos))
  gx = np.asarray(kin(jp.asarray(X)))
  for c in sel:
    s, b = geom[c]
    ref = np.linalg.norm(gx[:, s] - gx[:, b], axis=1) - h - m.geom_size[s, 0]
    errs.append(np.abs(np.asarray(d2[:, c]) - ref).max())
  res['U-A2 cube g=1 vs sphere-sphere max err'] = float(max(errs))
  # U-A2 bar: box (a, a, L) at g = 1 vs sphere-capsule radius a, half-length L - a
  a_, L_ = 0.01, 0.06
  P = rng.normal(0, 0.05, (1000, 3)); rs = 0.006
  bh = jp.asarray([a_, a_, L_])
  dbar = jax.vmap(lambda p: CP._sphere_box(p, rs, jp.zeros(3), jp.eye(3), bh, a_)[0])(jp.asarray(P))
  seg = np.clip(P[:, 2], -(L_ - a_), L_ - a_)
  ref = np.linalg.norm(P - np.stack([0 * seg, 0 * seg, seg], 1), axis=1) - a_ - rs
  res['U-A2 bar g=1 vs capsule max err'] = float(np.abs(np.asarray(dbar) - ref).max())
  # U-A3: value, gradient, Hessian of dist w.r.t. the sphere centre finite (including centres inside the core)
  nonfin = 0
  for g in (0.3, 0.6, 1.0):
    hh = jp.asarray([0.025, 0.025, 0.025]); rho = 0.025 * g
    Pc = np.concatenate([rng.normal(0, 0.03, (900, 3)), rng.uniform(-(0.025 - rho), 0.025 - rho + 1e-12, (100, 3))])
    fd = lambda p: CP._sphere_box(p, 0.006, jp.zeros(3), jp.eye(3), hh, rho)[0]
    v = jax.vmap(fd)(jp.asarray(Pc)); gr = jax.vmap(jax.grad(fd))(jp.asarray(Pc)); He = jax.vmap(jax.hessian(fd))(jp.asarray(Pc))
    nonfin += int((~np.isfinite(np.asarray(v))).sum() + (~np.isfinite(np.asarray(gr))).any(1).sum() + (~np.isfinite(np.asarray(He))).any((1, 2)).sum())
  res['U-A3 non-finite (3000 pts x val/grad/hess)'] = nonfin
  # U-A6: scope robot -- every non-robot pair identical to the sharp collider; judge model (ffm -1) untouched with gj 0
  nonrob = ~rob
  res['U-A6 non-robot pairs max|d| (g=1 robot)'] = float(jp.max(jp.abs(d2[:, nonrob] - d0[:, nonrob])))
  install(1.0, 0.0, 'robot'); fj = jax.vmap(contact_fn(task, -1.0)); dj, _, _, _ = fj(jp.asarray(X))
  install(); fj0 = jax.vmap(contact_fn(task, -1.0)); dj0, _, _, _ = fj0(jp.asarray(X))
  res['judge (ffm -1, gj 0) max|d| vs sharp'] = float(jp.max(jp.abs(dj - dj0)))
  rr = sel
  res['rounded-minus-sharp gap on pad-cubeA pairs (median, max) mm'] = [float(np.median(np.asarray(d2[:, rr] - d0[:, rr])) * 1e3), float(np.max(np.asarray(d2[:, rr] - d0[:, rr])) * 1e3)]
  # U-A5: planning transcription, g = 1: lifted dynamics with cf = law == true_step along the planning rollout of the witness
  for g in (1.0, 0.5):
    install(g, 0.0, 'robot')
    lms = IppasLiftedMultipleShooting(task, **LMS_KW); tr = lms.transcription
    us = W.WITNESS['GripperCubeLift'](task)
    for mult in (1.0, 1e-3):
      Xs, _ = lms.rollout(task.x_0, us, mult)
      eps = jp.asarray(tr.contact_smoothing * mult); nu = task.nu
      ts = tr.dynamics.true_step if hasattr(tr.dynamics, 'true_step') else tr.true_step
      def both(x, u):
        cf = -tr.stage_equality(x, jp.concatenate([u, jp.zeros(tr.nw - nu)]), None, eps)
        return tr.dynamics(x, jp.concatenate([u, cf])), ts(x, u, eps)[0]
      a1, a2 = jax.jit(jax.vmap(both))(jp.asarray(Xs[:-1]), jp.asarray(us))
      res[f'U-A5 g={g} mult={mult:g} max|lifted - true_step|'] = float(jp.max(jp.abs(a1 - a2)))
  # U-A8: timing of the law Jacobian (planning model), sharp vs g = 1
  for g in (0.0, 1.0):
    install(g, 0.0, 'robot')
    lms = IppasLiftedMultipleShooting(task, **LMS_KW); tr = lms.transcription
    nu = task.nu
    J = jax.jit(jax.vmap(jax.jacfwd(lambda x, u: tr.stage_equality(x, jp.concatenate([u, jp.zeros(tr.nw - nu)]), None, jp.asarray(tr.contact_smoothing)), argnums=(0, 1))))
    xb = jp.asarray(X[:50]); ub = jp.zeros((50, nu))
    jax.block_until_ready(J(xb, ub)); t0 = time.perf_counter()
    for _ in range(10):
      jax.block_until_ready(J(xb, ub))
    res[f'U-A8 law-Jacobian 50 states, g={g} (ms)'] = round((time.perf_counter() - t0) * 100, 2)
  install()
  for k, v in res.items():
    print(k, v, flush=True)
  return res


def pa1(seeds=(0, 1, 2), gs=(0.3, 0.6, 1.0), mults=(1.0, 0.1, 0.01, 1e-3), name='GripperCubeLift'):
  """P-A1: witness rolled in the rounded planning model (true_step of the planning transcription at level mult)."""
  out = []
  for g in (0.0,) + tuple(gs):
    install(g, 0.0, 'robot')
    for s in seeds:
      task = T.TASKS[name](s)
      lms = IppasLiftedMultipleShooting(task, **LMS_KW)
      us = W.WITNESS[name](task)
      row = dict(g=g, seed=s)
      for mu in mults:
        Xs, _ = lms.rollout(task.x_0, us, mu)
        row[f'm{mu:g}'] = round(metric(task, Xs[-1]), 5)
      truem = IppasLiftedMultipleShooting(task)   # judge with GJ = 0 -> sharp
      row['judge'] = round(metric(task, truem.rollout(task.x_0, us, 0.0)[0][-1]), 5)
      print(json.dumps(row), flush=True); out.append(row)
  install()
  return out


def ua4(path):
  """U-A4: witness sim_true states of seeds 0-2 under the CURRENT process env (run once with the patch, once without)."""
  if os.environ.get('ROUND_G'):
    RP.apply()
  from simtools import sim_true
  Xs = {}
  for s in range(3):
    t = T.TASKS['GripperCubeLift'](s)
    X = sim_true(t, W.WITNESS['GripperCubeLift'](t)); Xs[f's{s}'] = X
    print('seed', s, 'metric', metric(t, X[-1]), flush=True)
  np.savez(path, **Xs)


if __name__ == '__main__':
  cmd = sys.argv[1] if len(sys.argv) > 1 else 'units'
  if cmd == 'units':
    units()
  elif cmd == 'pa1':
    pa1()
  elif cmd == 'ua4':
    ua4(sys.argv[2])


def timing(reps=40):
  """U-A8 in isolation: law Jacobian (50 states) for sharp (package collider), g = 0.001 through the patch, g = 1."""
  rng = np.random.default_rng(1); task = T.TASKS['GripperCubeLift'](0); X = states(task, 50, rng)
  for lab, g in (('sharp', 0.0), ('patch g=0.001', 0.001), ('g=1', 1.0), ('sharp again', 0.0)):
    install(g, 0.0, 'robot')
    lms = IppasLiftedMultipleShooting(task, **LMS_KW); tr = lms.transcription; nu = task.nu
    J = jax.jit(jax.vmap(jax.jacfwd(lambda x, u: tr.stage_equality(x, jp.concatenate([u, jp.zeros(tr.nw - nu)]), None, jp.asarray(tr.contact_smoothing)), argnums=(0, 1))))
    xb = jp.asarray(X); ub = jp.zeros((50, nu)); jax.block_until_ready(J(xb, ub))
    ts = []
    for _ in range(reps):
      t0 = time.perf_counter(); jax.block_until_ready(J(xb, ub)); ts.append(time.perf_counter() - t0)
    print(f'U-A8 {lab}: median {np.median(ts) * 1e3:.2f} ms, min {np.min(ts) * 1e3:.2f} ms', flush=True)
  install()


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'timing':
  timing()


def cyl_tests():
  """ROUND_MODE=cyl: analytic cylinder at g = 1, sharp box at g = 0.001, finite derivatives, U-A5, P-A1."""
  rng = np.random.default_rng(2)
  col = RP.make_collider(ORIG, dict(g=1.0, gj=1.0, scope='all', mode='cyl'))
  # reach the per-pair function through a tiny closure: rebuild it the same way make_collider does
  import types
  one = [c.cell_contents for c in col.__closure__ if isinstance(c.cell_contents, types.FunctionType) and c.cell_contents.__name__ == 'one'][0]
  h = jp.asarray([0.025, 0.025, 0.025]); rs = 0.006
  P = rng.normal(0, 0.04, (2000, 3))
  d1 = np.asarray(jax.vmap(lambda p: one(p, rs, jp.zeros(3), jp.eye(3), h, 1.0)[0])(jp.asarray(P)))
  rxy = np.linalg.norm(P[:, :2], axis=1); sxy = rxy - 0.025; sz = np.abs(P[:, 2]) - 0.025
  ref = np.where((sxy > 0) & (sz > 0), np.hypot(np.maximum(sxy, 0), np.maximum(sz, 0)), np.maximum(sxy, sz)) - rs
  print('cyl g=1 vs analytic cylinder: max err', np.abs(d1 - ref).max(), flush=True)
  d0 = np.asarray(jax.vmap(lambda p: one(p, rs, jp.zeros(3), jp.eye(3), h, 0.001)[0])(jp.asarray(P)))
  ds = np.asarray(jax.vmap(lambda p: CP._sphere_box(p, rs, jp.zeros(3), jp.eye(3), h, 0.025 * 0.001)[0])(jp.asarray(P)))
  out = ds > 0
  print('cyl g=0.001 vs sharp box: max err outside', np.abs(d0 - ds)[out].max(), ' inside', np.abs(d0 - ds)[~out].max(), flush=True)
  nf = 0
  for g in (0.3, 1.0):
    f = lambda p: one(p, rs, jp.zeros(3), jp.eye(3), h, g)[0]
    Pc = np.concatenate([P[:500], rng.uniform(-0.02, 0.02, (100, 3))])
    gr = jax.vmap(jax.grad(f))(jp.asarray(Pc)); He = jax.vmap(jax.hessian(f))(jp.asarray(Pc))
    nf += int((~np.isfinite(np.asarray(gr))).any(1).sum() + (~np.isfinite(np.asarray(He))).any((1, 2)).sum())
  print('cyl non-finite grad/hess', nf, flush=True)
  task = T.TASKS['GripperCubeLift'](0)
  install(1.0, 0.0, 'robot', 'cyl')
  lms = IppasLiftedMultipleShooting(task, **LMS_KW); tr = lms.transcription; nu = task.nu
  us = W.WITNESS['GripperCubeLift'](task)
  Xs, _ = lms.rollout(task.x_0, us, 1e-3); eps = jp.asarray(tr.contact_smoothing * 1e-3)
  def both(x, u):
    cf = -tr.stage_equality(x, jp.concatenate([u, jp.zeros(tr.nw - nu)]), None, eps)
    return tr.dynamics(x, jp.concatenate([u, cf])), tr.true_step(x, u, eps)[0]
  a1, a2 = jax.jit(jax.vmap(both))(jp.asarray(Xs[:-1]), jp.asarray(us))
  print('cyl U-A5 max|lifted - true_step|', float(jp.max(jp.abs(a1 - a2))), flush=True)
  install()
  for g in (0.5, 1.0):
    install(g, 0.0, 'robot', 'cyl')
    for s in range(3):
      t = T.TASKS['GripperCubeLift'](s); lms = IppasLiftedMultipleShooting(t, **LMS_KW); u = W.WITNESS['GripperCubeLift'](t)
      print('cyl P-A1 g', g, 'seed', s, {f'm{mu:g}': round(metric(t, lms.rollout(t.x_0, u, mu)[0][-1]), 5) for mu in (1.0, 0.1, 0.01, 1e-3)}, flush=True)
  install()


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'cyl':
  cyl_tests()
