"""Shared harness for the external baselines (2026-12-01).

Every baseline returns a control sequence ``us`` (N, nu) in the task's own control convention.  It is judged here, the
same way as our method: open-loop execution under the honest true law (friction gate TGATE 0.5 mm on the true law only
+ consistent SAP true step), from the task's x0, at the plan's dt and at dt/2 (each control held for 2 fine steps).

  success   r <= 0.01 at dt, where r = r_T (final state) for ordinary tasks and r_H (max over the last K_H = 5 coarse
            steps, object-only metric_Q) for held (grasp) tasks
  robust    success at dt AND at dt/2

Usage from a baseline driver:
    import bl_common as C
    task = C.make_task('PushT2dHard', 3)
    res = C.judge('PushT2dHard', 3, us)                # dict(r_T, r_H, r_T_half, r_H_half, success, robust, ...)
    C.write_row(out_jsonl, dict(method=..., task=..., seed=..., time=..., **res), us)

Plans are stored inline in the row (float64, base64) to keep the scratch file count down.
"""
import base64
import copy
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.abspath(os.path.join(_HERE, '..', '..'))
REPO = os.path.abspath(os.path.join(DOCS, '..', '..'))          # mujodico-main-dev
for _d in ('handoff_2026-11-14/followup/scripts', 'handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts',
           'handoff_2026-11-22/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
           'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts', 'handoff_2026-11-29_local/scripts',
           'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-30_liftstack/scripts'):
  _p = os.path.join(DOCS, _d)
  if _p not in sys.path:
    sys.path.append(_p)
if _HERE not in sys.path:
  sys.path.insert(0, _HERE)

os.environ.setdefault('IPPAS_EXPORT', '')   # the judge patches are not part of the export key

import numpy as np  # noqa: E402

_PATCHED = False


def enable_honest_law(tgate_mm: float = None):
  """TGATE (true law only) + TRUE_STEP=sap.  Must run before any transcription is built.  Idempotent."""
  global _PATCHED
  if _PATCHED:
    return
  import tgate_patch, truestep_patch
  tgate_mm = float(os.environ.get('TGATE', '0.5')) if tgate_mm is None else tgate_mm
  tgate_patch.enable(tgate_mm * 1e-3, os.environ.get('TGATE_SCOPE', 'true'))
  truestep_patch.enable()
  _PATCHED = True


_REG = {}


def _registry():
  if not _REG:
    import bench_tasks as T  # noqa
    import mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks  # noqa
    import extra_tasks, hard_tasks  # noqa
    from mujodico.examples import benchmark_ippas as B
    _REG['T'] = T
    _REG['B'] = B
  return _REG


def make_task(name: str, seed: int):
  R = _registry()
  if name in R['T'].TASKS:
    return R['T'].TASKS[name](seed)
  return R['B'].make_task(name, seed)


# Tasks judged on the held metric (object pose held over the last K_H steps; cube-only for the gripper).
HELD_PREFIXES = ('Gripper', 'AllegroBarLift')
HELD_K = int(os.environ.get('HELD_K', '5'))


def is_held(name: str) -> bool:
  return name.startswith(HELD_PREFIXES)


def metric_fn(task):
  from mujodico.examples.methods import util
  Q = np.asarray(getattr(task, 'metric_Q', task.Q))
  g = np.asarray(task.x_goal)
  return lambda x: float(util.state_cost(Q, g, np.asarray(x), task.quaternion_w_idxs))


def fine_task(task, k: int = 2):
  """Same task at dt/k (model copy with the timestep divided, horizon multiplied); for rollouts only."""
  import mujoco
  t = copy.copy(task)
  m = copy.deepcopy(task.model)
  m.opt.timestep = task.model.opt.timestep / k
  object.__setattr__(t, 'model', m)
  object.__setattr__(t, 'horizon', task.horizon * k)
  return t


_SIM = {}


def _simulator(task):
  """IppasLMS instance used only for its true-law rollout (CPU device), cached per model."""
  import jax
  from mujodico.examples.methods import IppasLiftedMultipleShooting
  m = task.model
  key = (type(task).__name__, task.horizon, float(m.opt.timestep), m.geom_pos.tobytes(), m.geom_size.tobytes(),
         m.body_mass.tobytes())
  if key not in _SIM:
    with jax.default_device(jax.devices('cpu')[0]):
      _SIM[key] = IppasLiftedMultipleShooting(task)
  sim = _SIM[key]
  sim.update(task) if type(sim._task) is type(task) else None
  return sim


def rollout_true(task, us, x0=None):
  """Honest true-law rollout (N+1, nx) on the CPU device."""
  import jax
  enable_honest_law()
  sim = _simulator(task)
  x0 = task.x_0 if x0 is None else x0
  with jax.default_device(jax.devices('cpu')[0]):
    X, _ = sim.rollout(np.asarray(x0, np.float64), np.asarray(us, np.float64), 0.0)
  return np.asarray(X)


def judge(name: str, seed: int, us, task=None, fine: bool = True):
  """Honest judge of controls `us` for task `name`/`seed`.  Returns a dict of plain floats/bools."""
  task = make_task(name, seed) if task is None else task
  us = np.asarray(us, np.float64)
  met = metric_fn(task)
  K = HELD_K
  X = rollout_true(task, us)
  finite = bool(np.isfinite(X).all())
  rT = met(X[-1]) if finite else float('inf')
  rH = max(met(x) for x in X[-K - 1:]) if finite else float('inf')
  out = dict(r_T=rT, r_H=rH, finite=finite, held_task=is_held(name))
  r = rH if is_held(name) else rT
  out['r'] = r
  out['success'] = bool(r <= 0.01)
  if fine:
    tf = fine_task(task, 2)
    Xf = rollout_true(tf, np.repeat(us, 2, 0))[::2]
    ff = bool(np.isfinite(Xf).all())
    rTf = met(Xf[-1]) if ff else float('inf')
    rHf = max(met(x) for x in Xf[-K - 1:]) if ff else float('inf')
    out.update(r_T_half=rTf, r_H_half=rHf)
    rf = rHf if is_held(name) else rTf
    out['r_half'] = rf
    out['robust'] = bool(out['success'] and rf <= 0.01)
  return out


def task_cost(task):
  """Planning objective used by derivative-free / search baselines: the task's own quadratic cost
  sum_k l(x_k, u_k) + l_T(x_N) (Q, R, Qf, u_ref, quaternion-aware), as in every transcription of this repo."""
  from mujodico.examples.methods import util
  Q, Qf, R = (np.asarray(a) for a in (task.Q, task.Qf, task.R))
  g, ur, qi = np.asarray(task.x_goal), np.asarray(task.u_ref), task.quaternion_w_idxs

  def J(X, us):
    c = sum(util.state_cost(Q, g, x, qi) + util.control_cost(R, ur, u) for x, u in zip(X[:-1], us))
    return float(c + util.state_cost(Qf, g, X[-1], qi))
  return J


def enc(a):
  a = np.ascontiguousarray(np.asarray(a, np.float64))
  return dict(shape=list(a.shape), b64=base64.b64encode(a.tobytes()).decode())


def dec(d):
  return np.frombuffer(base64.b64decode(d['b64']), np.float64).reshape(d['shape'])


def write_row(path, row, us=None):
  row = dict(row)
  if us is not None:
    row['us'] = enc(us)
  row.setdefault('wall', time.strftime('%Y-%m-%d %H:%M:%S'))
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  with open(path, 'a') as f:
    f.write(json.dumps(row, default=float) + '\n')
  print(json.dumps({k: v for k, v in row.items() if k != 'us'}, default=float), flush=True)


def read_rows(path):
  if not os.path.exists(path):
    return []
  return [json.loads(l) for l in open(path) if l.strip()]


def done_seeds(path, method, task):
  return {r['seed'] for r in read_rows(path) if r.get('method') == method and r.get('task') == task}


# Task suites of the paper (rss/main.tex, Sec. results).  name -> seeds.
SUITES = {
    'gate': {'FingersSphere2dRandomizedHardLong': range(24), 'FingersSphere2dRandomized': range(24),
             'PushSphere2d': range(10), 'PushSphere2dHard': range(10), 'AllegroBallTableHard': range(10),
             'PushMultiSphere2d': range(6), 'PushBox2d': range(6), 'PushSquareKnobTable': range(20),
             'AllegroPen': range(1), 'AllegroCube': range(2)},
    'multistroke': {'PushT2dHard': range(6), 'AllegroPen': range(1)},
    'grasp': {'GripperCapsuleLift': range(20), 'GripperCubeLift': range(40, 80), 'GripperCubeStack': range(10),
              'AllegroBarLift': range(20)},
    'planar_push': {'PushBox2d': range(6), 'PushT2dHard': range(6)},     # where GCS-SDP / SPOT models exist
}
