"""Shared helpers for the capsule-vs-cube mechanism analysis (2026-11-25).
contact_table(task) -> per-contact static info; kin(task) -> jitted fn X -> (dist, frame, pos) per contact;
world_forces(task, X, C) -> per contact normal / friction force vectors on the OBJECT side (world frame)."""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-14', 'followup', 'scripts'))
import numpy as np, jax, jax.numpy as jp, mujoco
jax.config.update('jax_enable_x64', True)
import bench_tasks as T
sys.path.insert(0, HERE)
import mech_tasks  # noqa
if float(os.environ.get('ROUND_GJ', '0') or 0) > 0:   # analyse in a rounded geometry (same env as the solver's round_patch; this model is a 'judge' model)
  import round_patch as _RP
  _RP.apply()
from mujodico import mjx
from mujodico.trajopt._src import transcriptions as trx

_K = {}


def setup(task):
  key = type(task).__name__
  if key in _K:
    return _K[key]
  m = task.model
  mm = mjx.put_model(m, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=task.contact_smoothing)
  cf_addr, contacts = trx._extract_contact_indices(mm)
  d0 = mjx.make_data(mm, impl=mm.impl)
  def one(x):
    d = d0.replace(qpos=x[:m.nq], qvel=x[m.nq:m.nq + m.nv])
    d = mjx.fwd_position(mm, d)
    c = d._impl.contact
    return c.dist, c.frame, c.pos, c.geom
  f = jax.jit(jax.vmap(one))
  dist, frame, pos, geom = f(jp.asarray(task.x_0)[None])
  geom = np.asarray(geom[0])
  names = [(m.geom(int(a)).name, m.geom(int(b)).name) for a, b in geom]
  _K[key] = dict(mm=mm, contacts=contacts, f=f, geom=geom, names=names, cf_addr=cf_addr)
  return _K[key]


def kin(task, X):
  k = setup(task)
  dist, frame, pos, _ = k['f'](jp.asarray(X))
  return np.asarray(dist), np.asarray(frame), np.asarray(pos)


def world_forces(task, X, C):
  """X (N+1, nx), C (N, ncf) -> dict with per-contact arrays over the N stages:
  fn (N, nc) normal force magnitude, Fn (N, nc, 3), Ft (N, nc, 3) world force vectors along frame[0] (normal) and
  tangents; sign convention: as applied by the constraint on geom2 (frame normal points geom1 -> geom2)."""
  k = setup(task); cts = k['contacts']
  dist, frame, pos = kin(task, X[:-1])
  N, nc = dist.shape
  fn = np.zeros((N, nc)); Fn = np.zeros((N, nc, 3)); Ft = np.zeros((N, nc, 3))
  for i, ct in enumerate(cts):
    n = frame[:, i, 0]; t1 = frame[:, i, 1]; t2 = frame[:, i, 2]
    c = C[:, ct.cf_index:ct.cf_index + (2 * (ct.dim - 1) if ct.type == trx._Contact.Type.PYRAMIDAL else ct.dim)]
    if ct.type == trx._Contact.Type.PYRAMIDAL:
      mu = np.asarray(ct.friction)
      fn[:, i] = c.sum(1)
      ft1 = mu[0] * (c[:, 0] - c[:, 1]); ft2 = mu[1] * (c[:, 2] - c[:, 3])
    else:
      fn[:, i] = c[:, 0]; ft1 = c[:, 1]; ft2 = c[:, 2] if ct.dim > 2 else 0 * c[:, 0]
    Fn[:, i] = fn[:, i, None] * n
    Ft[:, i] = ft1[:, None] * t1 + ft2[:, None] * t2
  return dict(dist=dist, frame=frame, pos=pos, fn=fn, Fn=Fn, Ft=Ft, names=k['names'])
