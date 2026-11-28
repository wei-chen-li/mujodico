"""Before/after visualization for hard cases: one-shot plan vs WVCP, both replayed open-loop
under the full true law (all SAP constraint forces, unsmoothed) from the task's x0.

usage: MUJOCO_GL=egl viz_cmp.py <Task> <seed> <new.npz> <K> <out_dir> <name> [<old.npz>]
Writes <out_dir>/<name>.mp4 (panels: [one-shot,] WVCP) and <out_dir>/<name>.png (object dofs and
actuated joints vs time, window boundaries marked), and prints a JSON line of the replay costs.
"""
import os, sys, json, subprocess, shutil
import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hard_tasks  # noqa: F401
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util


def render(task, xs_list, titles, path, stride, width=360):
  m = task.model; d = mujoco.MjData(m); r = mujoco.Renderer(m, width, width)
  cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  nq = m.nq; pts = []
  for xs in xs_list:
    for k in range(0, xs.shape[0], max(1, xs.shape[0] // 50)):
      d.qpos[:] = xs[k, :nq]; mujoco.mj_kinematics(m, d)
      pts.append(d.geom_xpos[m.geom_bodyid > 0].copy())
  pts = np.concatenate(pts); lo, hi = pts.min(0), pts.max(0)
  span = float(max(hi[0] - lo[0], hi[1] - lo[1])) / 2 + 0.1
  cam.lookat[:] = (lo + hi) / 2
  cam.distance = span / np.tan(np.deg2rad(m.vis.global_.fovy / 2))
  cam.elevation = -90.0; cam.azimuth = 90.0
  dt = m.opt.timestep; N = xs_list[0].shape[0]; frames = []
  for k in list(range(0, N, stride)) + [N - 1] * 12:   # hold the final frame ~0.5 s
    panels = []
    for xs, ti in zip(xs_list, titles):
      d.qpos[:] = xs[k, :nq]; mujoco.mj_forward(m, d); r.update_scene(d, cam)
      img = Image.fromarray(r.render()); dr = ImageDraw.Draw(img)
      dr.rectangle([0, 0, width, 18], fill=(255, 255, 255))
      dr.text((4, 3), f'{ti(k) if callable(ti) else ti}  t={k * dt:.2f}s', fill=(0, 0, 0))
      panels.append(np.asarray(img))
    frames.append(np.concatenate(panels, 1))
  fps = max(1, int(round(1.0 / (dt * stride))))
  tmp = path + '_frames'; os.makedirs(tmp, exist_ok=True)
  for i, f in enumerate(frames): Image.fromarray(f).save(f'{tmp}/{i:05d}.png')
  subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', f'{tmp}/%05d.png',
                  '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-crf', '26',
                  path + '.mp4'], check=True)
  shutil.rmtree(tmp)


def main(name, seed, new, K, out, tag, old=None):
  os.makedirs(out, exist_ok=True)
  task = make_task(name, seed); m = task.model; nq = m.nq; dt = m.opt.timestep
  sol = IppasLiftedMultipleShooting(task)   # full_law_rollout = True
  cost = lambda x: float(util.state_cost(task.Q, task.x_goal, x[-1], task.quaternion_w_idxs))
  un = np.load(new)['us']; xn = np.asarray(sol.rollout(task.x_0, un, 0.0)[0])
  xo = None
  if old:
    uo = np.load(old)['us']; xo = np.asarray(sol.rollout(task.x_0, uo, 0.0)[0])
  N = un.shape[0]; bounds = np.linspace(0, N, K + 1).round().astype(int)
  win = lambda k: f'WVCP window {min(np.searchsorted(bounds, k, side="right"), K)}/{K}'
  xs_list, titles = [xn], [win]
  if xo is not None:
    xs_list, titles = [xo, xn], ['one-shot', win]
  render(task, xs_list, titles, f'{out}/{tag}', stride=max(1, N // 150))
  # time series sheet
  t = np.arange(N + 1) * dt
  qw = np.diag(task.Q)[:nq]; obj = [i for i in range(nq) if qw[i] > 0]
  act_j = [int(m.actuator_trnid[a, 0]) for a in range(m.nu)]
  fig, ax = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
  for i in obj:
    jid = int(np.searchsorted(m.jnt_qposadr, i, side='right') - 1)
    nm = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or 'j') + f'[{i - m.jnt_qposadr[jid]}]'
    hinge = m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE
    conv = np.rad2deg if hinge else (lambda v: v)
    l, = ax[0].plot(t, conv(xn[:, i]), lw=1.8, label=f'{nm} WVCP')
    if xo is not None:
      ax[0].plot(t, conv(xo[:, i]), '--', lw=1.2, color=l.get_color(), alpha=0.8, label=f'{nm} one-shot')
    ax[0].axhline(conv(task.x_goal[i]), color=l.get_color(), lw=0.8, ls=':')
  ax[0].set_ylabel('object dof (deg or m)\ndotted = goal'); ax[0].legend(fontsize=7, ncol=3)
  ttl = f'{name} seed {seed}, true-law open-loop goal cost: WVCP {cost(xn):.2g}'
  if xo is not None: ttl += f', one-shot {cost(xo):.2g}'
  ax[0].set_title(ttl, fontsize=10)
  for jj in act_j:
    q = int(m.jnt_qposadr[jj]); nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jj)
    hinge = m.jnt_type[jj] == mujoco.mjtJoint.mjJNT_HINGE; conv = np.rad2deg if hinge else (lambda v: v)
    l, = ax[1].plot(t, conv(xn[:, q]), lw=1.2, label=nm)
    if m.jnt_limited[jj]:
      for b in m.jnt_range[jj]: ax[1].axhline(conv(b), color=l.get_color(), lw=0.6, ls=':')
  ax[1].set_ylabel('WVCP actuated joints\n(deg or m; dotted = limits)'); ax[1].legend(fontsize=7, ncol=4)
  ax[1].set_xlabel('time (s); grey lines = window boundaries')
  for a in ax:
    for b in bounds[1:-1]: a.axvline(b * dt, color='0.6', lw=0.7)
  plt.tight_layout(); plt.savefig(f'{out}/{tag}.png', dpi=100); plt.close()
  def errs(x):
    o = {}
    for i in obj:
      jid = int(np.searchsorted(m.jnt_qposadr, i, side='right') - 1)
      h = m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE; e = x[-1, i] - task.x_goal[i]
      o[f'q{i}'] = round(float(np.rad2deg(e)), 1) if h else round(float(e * 100), 1)  # deg or cm
    return o
  row = dict(new_err=errs(xn), old_err=None if xo is None else errs(xo), tag=tag, task=name, seed=seed, new=cost(xn), old=None if xo is None else cost(xo),
             new_finite=bool(np.isfinite(xn).all()))
  print(json.dumps(row), flush=True)


if __name__ == '__main__':
  a = sys.argv[1:]
  main(a[0], int(a[1]), a[2], int(a[3]), a[4], a[5], a[6] if len(a) > 6 else None)
