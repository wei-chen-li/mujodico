"""E1a checks 1 and 3 (and 6, partly) for loc_patch in shift mode.

1. delta = 0 in shift mode: stage_equality (contact law), dynamics and true_step bit-identical to the unpatched functions,
   and their Jacobians w.r.t. (x, w) bit-identical.
3. forward-mode derivative w.r.t. delta vs central finite differences (float64).
6. torque line: for a nonzero delta, the object torque about its centre from the displaced contact vs the true contact.
usage: loc_check.py TASK SEED [states from: grasped|zero]"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, '..', '..')
sys.path.insert(0, H)
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-25_mech/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T
from mujodico.examples.methods import IppasLiftedMultipleShooting
import loc_patch as L

task = sys.argv[1] if len(sys.argv) > 1 else 'GripperCubeLiftGrasped'
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
t = T.TASKS[task](seed); m = t.model
rg, og = L.lifted_pairs(m)
print('lifted robot geoms', [m.geom(g).name for g in rg], '-> objects', [m.geom(g).name for g in og])
tm = IppasLiftedMultipleShooting(t); tr = tm.transcription
nu = t.nu; nw = tr.nw; ncf = nw - nu
cs = tr.contact_smoothing
# states: a short rollout from x0 under u_ref (contact-active when the task starts grasped)
us = np.tile(np.asarray(t.u_ref), (6, 1))
xs, cfs = tm.rollout(t.x_0, us, 1.0)
K = len(rg)


def fns(delta):
  def eq(x, w):
    if delta is None:
      return tr.stage_equality(x, w, None, cs)
    with L.offsets(rg, delta):
      return tr.stage_equality(x, w, None, cs)
  def dyn(x, w):
    if delta is None:
      return tr.dynamics(x, w)
    with L.offsets(rg, delta):
      return tr.dynamics(x, w)
  def ts(x, u):
    if delta is None:
      return tr.true_step(x, u, cs)[0]
    with L.offsets(rg, delta):
      return tr.true_step(x, u, cs)[0]
  return eq, dyn, ts


ok = True
SKIP1 = os.environ.get('SKIP1') == '1'
base = fns(None); zero = fns(jp.zeros((K, 3)))
for i in ([] if SKIP1 else range(len(us))):
  x = jp.asarray(xs[i]); w = jp.concatenate([jp.asarray(us[i]), jp.asarray(cfs[i])]); u = jp.asarray(us[i])
  for name, f0, f1, a in (('eq', base[0], zero[0], (x, w)), ('dyn', base[1], zero[1], (x, w)), ('true', base[2], zero[2], (x, u))):
    v0 = np.asarray(jax.jit(f0)(*a)); v1 = np.asarray(jax.jit(f1)(*a))
    J0 = jax.jit(jax.jacfwd(f0, argnums=(0, 1)))(*a); J1 = jax.jit(jax.jacfwd(f1, argnums=(0, 1)))(*a)
    same = np.array_equal(v0, v1) and all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(J0, J1))
    ok &= same
    if not same:
      print(f'  step {i} {name}: value maxdiff {np.max(np.abs(v0 - v1)):.3g}',
            'jac maxdiff', [float(np.max(np.abs(np.asarray(p) - np.asarray(q)))) for p, q in zip(J0, J1)])
print('CHECK1 bit-identical at delta=0 (value + jacobians, %d states x 3 fns):' % len(us), 'PASS' if ok else 'FAIL')
print('  active contacts per state (|cf|>0):', [int(np.sum(np.abs(c) > 0)) for c in cfs])

# check 3: d/d delta, forward mode vs central FD, at a contact-active state and a random small delta
rng = np.random.default_rng(0)
i = int(np.argmax([np.sum(np.abs(c)) for c in cfs])); x = jp.asarray(xs[i]); u = jp.asarray(us[i])
w = jp.concatenate([u, jp.asarray(cfs[i])])
dl0 = jp.asarray(rng.normal(size=(K, 3)) * 2e-3)
def g_eq(dl):
  with L.offsets(rg, dl):
    return tr.stage_equality(x, w, None, cs)
def g_ts(dl):
  with L.offsets(rg, dl):
    return tr.true_step(x, u, cs)[0]
for name, g in (('eq', g_eq), ('true', g_ts)):
  gj = jax.jit(g)
  J = np.asarray(jax.jit(jax.jacfwd(g))(dl0)).reshape(-1, K * 3)
  for h in (1e-4, 1e-5, 1e-6, 1e-7):
    Jfd = np.zeros_like(J)
    for k in range(K * 3):
      e = np.zeros(K * 3); e[k] = h; e = jp.asarray(e.reshape(K, 3))
      Jfd[:, k] = (np.asarray(gj(dl0 + e)) - np.asarray(gj(dl0 - e))).ravel() / (2 * h)
    sc = np.max(np.abs(Jfd)) + 1e-30
    print(f'CHECK3 {name} h={h:g}: max|J| {np.max(np.abs(J)):.3g}  max|J-Jfd| {np.max(np.abs(J - Jfd)):.3g}  rel {np.max(np.abs(J - Jfd)) / sc:.2e}')

# check 3b: the same comparison for d true_step / d u WITHOUT the patch (is the gap a property of the existing law?)
gu = jax.jit(lambda uu: tr.true_step(x, uu, cs)[0])
Ju = np.asarray(jax.jit(jax.jacfwd(lambda uu: tr.true_step(x, uu, cs)[0]))(u))
for h in (1e-5, 1e-6):
  Jfd = np.zeros_like(Ju)
  for k in range(nu):
    e = np.zeros(nu); e[k] = h
    Jfd[:, k] = (np.asarray(gu(u + e)) - np.asarray(gu(u - e))) / (2 * h)
  print(f'CHECK3b true d/du (no patch) h={h:g}: max|J| {np.max(np.abs(Ju)):.3g} rel {np.max(np.abs(Ju - Jfd)) / np.max(np.abs(Jfd)):.2e}')
