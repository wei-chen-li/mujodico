"""Robustness judge (HANDOFF_model_homotopy.md section 7): a plan is robust if its OPEN-LOOP true-law rollout still solves
under small constant forces on the scored object.

  P       = { +-alpha m g e_x, +-alpha m g e_y, +-alpha m g e_z }   (6 perturbations, world frame, on cube A's free joint)
  rho(us) = fraction of P whose rollout has metric < 0.01;  worst = largest metric over P

The force enters the constraint (SAP) solve as qfrc_applied AND the force-application step as qfrc_extra (the stock
true_step builds fresh data in its second half, which would drop an applied force).  Zero force == sim_true bit for bit
(unit check: python robust_judge.py check).

usage: python robust_judge.py check | calib <out.jsonl> | plan <Task> <seed> <plan.npz> [alpha]
import: J = RobustJudge(task); J.score(us, alpha) -> dict(rho, worst, metrics)"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax, jax.numpy as jp, mujoco
jax.config.update('jax_enable_x64', True)
from mujodico import mjx
from mujodico.trajopt._src.experiment_transcriptions import _step_given_efc_force
from mujodico.examples.methods import util

_CACHE = {}


def scored_free_joint(task, name='cubeA'):
  m = task.model
  return int(m.jnt_dofadr[m.joint(name).id]), int(m.jnt_bodyid[m.joint(name).id])


class RobustJudge:
  def __init__(self, task, obj='cubeA'):
    key = (type(task).__name__, task.horizon)
    self.task = task
    m = task.model
    self.dof, self.body = scored_free_joint(task, obj)
    self.mass = float(m.body_subtreemass[self.body])
    self.g = float(np.linalg.norm(m.opt.gravity))
    if key not in _CACHE:
      cs = task.contact_smoothing * 0.01   # as IppasLiftedMultipleShooting(task) (smoothing_scale 0.01)
      model = mjx.put_model(m, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=cs)
      model0 = model.replace(opt=model.opt.replace(_impl=model.opt._impl.replace(contact_smoothing=0.0)))
      data = mjx.make_data(model, impl=model.impl)
      nq, nv = model.nq, model.nv

      def step(x, u, f):
        d = data.replace(qpos=x[:nq], qvel=x[nq:nq + nv], act=x[nq + nv:], ctrl=u, qfrc_applied=f)
        d = mjx.forward(model0, d)
        return _step_given_efc_force(model, x, u, d._impl.efc_force, f)

      def roll(x0, us, f):
        def body(x, u):
          xn = step(x, u, f)
          return xn, xn
        _, X = jax.lax.scan(body, x0, us)
        return jp.concatenate([x0[None], X], 0)
      qidx = list(task.quaternion_w_idxs)

      def metrics(x0, us, F, Q, g):
        XN = jax.vmap(lambda f: roll(x0, us, f)[-1])(F)
        return jax.vmap(lambda x: util.state_cost(Q, g, x, qidx))(XN)
      cpu = jax.devices('cpu')[0]
      _CACHE[key] = (jax.jit(roll, device=cpu), jax.jit(metrics, device=cpu))
    self._roll, self._metrics = _CACHE[key]

  def forces(self, alpha):
    nv = self.task.model.nv
    F = np.zeros((6, nv))
    for i in range(3):
      F[2 * i, self.dof + i] = alpha * self.mass * self.g
      F[2 * i + 1, self.dof + i] = -alpha * self.mass * self.g
    return F

  def score(self, us, alpha):
    t = self.task
    Q = np.asarray(getattr(t, 'metric_Q', t.Q))
    r = np.asarray(self._metrics(jp.asarray(t.x_0), jp.asarray(us), jp.asarray(self.forces(alpha)), jp.asarray(Q), jp.asarray(t.x_goal)))
    return dict(rho=float(np.mean(r < 0.01)), worst=float(r.max()), metrics=[round(float(v), 5) for v in r])

  def rollout(self, us, f=None):
    f = np.zeros(self.task.model.nv) if f is None else f
    return np.asarray(self._roll(jp.asarray(self.task.x_0), jp.asarray(us), jp.asarray(f)))


def check():
  import bench_tasks as T, witnesses as W
  from simtools import sim_true
  for name in ('GripperCubeLift', 'GripperCapsuleLift'):
    for s in range(2):
      t = T.TASKS[name](s); us = W.WITNESS[name](t)
      X0 = sim_true(t, us); X1 = RobustJudge(t).rollout(us)
      print(f'{name} s{s}: max|robust(0) - sim_true| = {np.abs(X1 - X0).max():.3g}', flush=True)


def calib(out):
  import bench_tasks as T, witnesses as W
  for name in ('GripperCubeLift', 'GripperCapsuleLift', 'GripperCubeStack'):
    for s in range(3):
      t = T.TASKS[name](s); us = W.WITNESS[name](t) if name in W.WITNESS else t.witness()
      J = RobustJudge(t)
      for al in (0.05, 0.1, 0.2, 0.3, 0.5):
        r = J.score(us, al)
        row = dict(task=name, seed=s, alpha=al, **r)
        print(json.dumps(row), flush=True)
        with open(out, 'a') as fh:
          fh.write(json.dumps(row) + '\n')


if __name__ == '__main__':
  cmd = sys.argv[1]
  if cmd == 'check':
    check()
  elif cmd == 'calib':
    calib(sys.argv[2])
  elif cmd == 'plan':
    import bench_tasks as T
    t = T.TASKS[sys.argv[2]](int(sys.argv[3])); us = np.load(sys.argv[4])['us']
    print(json.dumps(RobustJudge(t).score(us, float(sys.argv[5]) if len(sys.argv) > 5 else 0.1)))
