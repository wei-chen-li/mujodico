"""Render true-law (unsmoothed) open-loop rollouts of stored plans as filmstrips.
Usage from other scripts: import render_lib as RL; RL.strip(task_name, seed, npz_path, ks, cam, out_png)"""
import os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
D = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, D + '/handoff_2026-11-25_mech/scripts')
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, D + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, D + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from simtools import sim_true
T = M.T


def rollout(task_name, seed, npz):
  if task_name in T.TASKS:
    t = T.TASKS[task_name](seed)
  else:
    sys.path.insert(0, D + '/handoff_2026-11-22/scripts'); import extra_tasks  # noqa
    from mujodico.examples import benchmark_ippas as B
    t = B.make_task(task_name, seed)
  us = np.load(npz)['us']
  X = sim_true(t, us)
  return t, X


def frames(t, X, ks, cam, H=360, W=480):
  m = t.model
  m.vis.global_.offwidth = max(m.vis.global_.offwidth, W); m.vis.global_.offheight = max(m.vis.global_.offheight, H)
  d = mujoco.MjData(m)
  r = mujoco.Renderer(m, H, W)
  c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
  c.lookat[:] = cam['lookat']; c.distance = cam['dist']; c.azimuth = cam['az']; c.elevation = cam['el']
  opt = mujoco.MjvOption()
  out = []
  for k in ks:
    d.qpos[:] = X[k, :m.nq]; d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    r.update_scene(d, camera=c, scene_option=opt)
    out.append(r.render().copy())
  r.close()
  return out
