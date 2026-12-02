"""Shared helpers for E0-b part 3 and the readout census.  Import after sys.path setup (see _paths)."""
import os, sys
H = 'mujodico/docs'
for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
           'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
           'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts', 'handoff_2026-11-29_local/scripts',
           'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts', 'handoff_2026-11-30b_allegro/scripts',
           'handoff_2026-11-30_liftstack/scripts'):
  p = os.path.join(H, dd)
  if p not in sys.path:
    sys.path.insert(0, p)
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np, mujoco, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks  # noqa
try:
  import tool_tasks, clean_tasks  # noqa  (Allegro BBar tasks)
except Exception as e:  # pragma: no cover
  print('clean_tasks not importable:', repr(e)[:120])
from mujodico import mjx
import tgate_patch

CPU = jax.devices('cpu')[0]


def configure(arm):
  """arm in base | tgate_<mm> | ellip.  Returns a model-modifier (applied to the task's model) and sets the patch."""
  tgate_patch.disable()
  if arm.startswith('tgate'):
    tgate_patch.enable(float(arm.split('_')[1]) * 1e-3)
  def mod(m):
    if arm == 'ellip':
      m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  return mod


class Judge:
  """The judge's true-law rollout (IppasLiftedMultipleShooting.rollout at smoothing 0 = simtools.sim_true), built
  once per (task class, arm).  Call configure(arm) BEFORE constructing (the patch must be live at trace time)."""
  def __init__(self, task):
    from mujodico.examples.methods import IppasLiftedMultipleShooting
    with jax.default_device(CPU):
      self.tm = IppasLiftedMultipleShooting(task)
    self.task = task

  def rollout(self, task, us, x0=None):
    with jax.default_device(CPU):
      self.tm.update(task)
      x0 = task.x_0 if x0 is None else x0
      X, cfs = self.tm.rollout(np.asarray(x0, np.float64), np.asarray(us, np.float64), 0.0)
    return np.asarray(X), np.asarray(cfs)


def free_dofs(m):
  """(qpos adr, qvel index in x) of every free joint (objects)."""
  out = []
  for j in range(m.njnt):
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
      out.append((int(m.jnt_qposadr[j]), m.nq + int(m.jnt_dofadr[j]), m.body(int(m.jnt_bodyid[j])).name))
  return out
