"""Visualize a saved plan against its true-law replay.

usage: MUJOCO_GL=egl viz.py <Task> <seed> <plan.npz> <out_dir> [--no-video]

Writes to out_dir:
  <Task>_<seed>.gif / .mp4   side-by-side render: plan (left) | true-law open-loop replay (right)
  <Task>_<seed>.png          diagnostic sheet (object dof, contacts, forces, joints, controls)
  <Task>_<seed>.pkl          viser TaskPlayback; history[0] = plan, history[1] = true replay
                             (load with the "load" button of examples/visualizer.py)
"""
import os, sys, pickle, subprocess, shutil
import numpy as np
import jax, jax.numpy as jp
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.transcriptions import _extract_contact_indices
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hard_tasks  # noqa: F401


def contact_layout(task):
  model = mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx,
                        contact_smoothing=1e-6)
  cf_addr, contacts = _extract_contact_indices(model)
  starts = [c.cf_index for c in contacts] + [cf_addr.size]
  rows = [np.arange(starts[i], starts[i + 1]) for i in range(len(contacts))]
  d0 = mjx.make_data(model, impl=model.impl)
  geoms = np.asarray(jax.jit(mjx.fwd_position)(model, d0)._impl.contact.geom)
  nq, nv = task.model.nq, task.model.nv
  dist_fn = jax.jit(jax.vmap(lambda x: mjx.fwd_position(
      model, d0.replace(qpos=x[:nq], qvel=x[nq:nq + nv]))._impl.contact.dist))
  def gname(g):
    n = mujoco.mj_id2name(task.model, mujoco.mjtObj.mjOBJ_GEOM, int(g))
    if n: return n
    b = task.model.geom_bodyid[int(g)]
    return (mujoco.mj_id2name(task.model, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f'g{g}')
  labels = [f'{gname(a)}|{gname(b)}' for a, b in geoms]
  return rows, labels, dist_fn, [c.friction for c in contacts]


def forces(cfs, rows):
  """Pyramidal edges -> (normal, sliding ratio) per contact."""
  fn = np.stack([cfs[:, r].sum(1) for r in rows], 1)
  sl = []
  for r in rows:
    f = cfs[:, r]
    if f.shape[1] >= 2:
      pairs = [np.abs(f[:, 2 * j] - f[:, 2 * j + 1]) for j in range(f.shape[1] // 2)]
      sl.append(np.sqrt(sum(p ** 2 for p in pairs)) / np.maximum(f.sum(1), 1e-9))
    else:
      sl.append(np.zeros(f.shape[0]))
  return fn, np.stack(sl, 1)


def render(task, xs_list, titles, path, stride=1, width=360, fps=None):
  from PIL import Image, ImageDraw
  m = task.model
  d = mujoco.MjData(m)
  r = mujoco.Renderer(m, width, width)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  nq = m.nq
  # fit the view to every body over every frame of every trajectory (plus geom size margin)
  pts = []
  for xs in xs_list[:1]:   # the plan defines the region of interest
    for k in range(0, xs.shape[0], max(1, xs.shape[0] // 50)):
      d.qpos[:] = xs[k, :nq]; mujoco.mj_kinematics(m, d)
      pts.append(d.geom_xpos[m.geom_bodyid > 0].copy())
  pts = np.concatenate(pts)
  lo, hi = pts.min(0), pts.max(0)
  span = float(max(hi[0] - lo[0], hi[1] - lo[1])) / 2 + 0.1
  cam.lookat[:] = (lo + hi) / 2
  cam.distance = span / np.tan(np.deg2rad(m.vis.global_.fovy / 2))
  cam.elevation = -90.0
  cam.azimuth = 90.0
  dt = m.opt.timestep
  frames = []
  N = xs_list[0].shape[0]
  for k in range(0, N, stride):
    panels = []
    for xs, ti in zip(xs_list, titles):
      d.qpos[:] = xs[k, :nq]
      mujoco.mj_forward(m, d)
      r.update_scene(d, cam)
      img = Image.fromarray(r.render())
      dr = ImageDraw.Draw(img)
      dr.rectangle([0, 0, width, 18], fill=(255, 255, 255))
      dr.text((4, 3), f'{ti}  t={k * dt:.2f}s', fill=(0, 0, 0))
      panels.append(np.asarray(img))
    frames.append(np.concatenate(panels, 1))
  fps = fps or max(1, int(round(1.0 / (dt * stride))))
  imgs = [Image.fromarray(f) for f in frames]
  imgs[0].save(path + '.gif', save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
  if shutil.which('ffmpeg'):
    tmp = path + '_frames'
    os.makedirs(tmp, exist_ok=True)
    for i, im in enumerate(imgs): im.save(f'{tmp}/{i:05d}.png')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', f'{tmp}/%05d.png',
                    '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', path + '.mp4'], check=True)
    shutil.rmtree(tmp)


def main(name, seed, npz, out, video=True):
  os.makedirs(out, exist_ok=True)
  task = make_task(name, seed)
  z = np.load(npz)
  xs, us, cfs = z['xs'], z['us'], z['cfs']
  truem = IppasLiftedMultipleShooting(task)
  xt, cft = truem.rollout(xs[0], us, 0.0)
  if cfs.shape[1] == 0:   # stitched (WVCP) plans: the plan is the true-law trajectory
    cfs = cft
  rows, labels, dist_fn, fr = contact_layout(task)
  dp = np.asarray(dist_fn(jp.asarray(xs[:-1])))
  dtr = np.asarray(dist_fn(jp.asarray(xt[:-1])))
  fnp, slp = forces(cfs, rows)
  fnt, slt = forces(cft, rows)
  goal_p = float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs))
  goal_t = float(util.state_cost(task.Q, task.x_goal, xt[-1], task.quaternion_w_idxs))
  m = task.model
  dt = m.opt.timestep
  N = us.shape[0]
  t = np.arange(N + 1) * dt
  tk = t[:-1]
  # Only contacts that ever carry force (plan or true) or come close.
  active = [i for i in range(len(rows)) if max(fnp[:, i].max(), fnt[:, i].max()) > 1e-3 or min(dp[:, i].min(), dtr[:, i].min()) < 0.01]
  nq = m.nq
  # Object dofs: those with goal weight; actuated joints: actuator trn ids.
  qw = np.diag(task.Q)[:nq]
  obj = [i for i in range(nq) if qw[i] > 0]
  act_j = [int(m.actuator_trnid[a, 0]) for a in range(m.nu)]
  act_q = [int(m.jnt_qposadr[j]) for j in act_j]
  fig, ax = plt.subplots(5, 1, figsize=(11, 15), sharex=True)
  for i in obj:
    jid = int(np.searchsorted(m.jnt_qposadr, i, side='right') - 1)
    nm = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or 'j') + f'[{i - m.jnt_qposadr[jid]}]'
    conv = np.rad2deg if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE else (lambda v: v)
    l, = ax[0].plot(t, conv(xs[:, i]), label=f'{nm} plan')
    ax[0].plot(t, conv(xt[:, i]), '--', color=l.get_color(), label=f'{nm} true')
    ax[0].axhline(conv(task.x_goal[i]), color=l.get_color(), lw=0.8, ls=':')
  ax[0].set_ylabel('object dof (deg or m)'); ax[0].legend(fontsize=7, ncol=2)
  ax[0].set_title(f'{name} seed {seed}: goal cost plan {goal_p:.3g}, true-law open-loop {goal_t:.3g}')
  for i in active:
    l, = ax[1].plot(tk, dp[:, i], label=labels[i])
    ax[1].plot(tk, dtr[:, i], '--', color=l.get_color())
  ax[1].axhline(0, color='k', lw=0.5); ax[1].set_ylim(-0.01, 0.06)
  ax[1].set_ylabel('contact gap φ (m)\nsolid plan, dashed true'); ax[1].legend(fontsize=6, ncol=3)
  for i in active:
    l, = ax[2].plot(tk, fnp[:, i], label=labels[i])
    ax[2].plot(tk, fnt[:, i], '--', color=l.get_color())
  ax[2].set_ylabel('normal impulse'); ax[2].legend(fontsize=6, ncol=3)
  for i in active:
    msk = fnp[:, i] > 1e-3 * max(fnp[:, i].max(), 1e-9)
    ax[3].plot(tk[msk], slp[msk, i], '.', ms=2, label=labels[i])
  ax[3].set_ylim(-0.05, 1.05); ax[3].set_ylabel('plan sliding ratio\n|f_t|/(μ f_n), 1 = slip')
  for jj, q in zip(act_j, act_q):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jj)
    hinge = m.jnt_type[jj] == mujoco.mjtJoint.mjJNT_HINGE
    conv = np.rad2deg if hinge else (lambda v: v)
    l, = ax[4].plot(t, conv(xs[:, q]), label=nm)
    if m.jnt_limited[jj]:
      for b in m.jnt_range[jj]: ax[4].axhline(conv(b), color=l.get_color(), lw=0.6, ls=':')
  ax[4].set_ylabel('actuated joints (deg or m)\n(dotted = limits)'); ax[4].legend(fontsize=7, ncol=4)
  ax[4].set_xlabel('time (s)')
  plt.tight_layout(); base = f'{out}/{name}_{seed}'
  plt.savefig(base + '.png', dpi=90); plt.close()
  # viser playback pickle
  try:
    from mujodico.examples.tasks.task_playback import TaskPlayback
    traj = dict(xs=xs, us=us, history=[dict(xs=xs, us=us), dict(xs=xt, us=us)])
    with open(base + '.pkl', 'wb') as f: pickle.dump(TaskPlayback(task, traj), f)
  except Exception as e:
    print('pickle skipped:', e)
  if video:
    stride = max(1, N // 150)
    render(task, [xs, xt], ['plan', 'true-law replay'], base, stride=stride)
  print(f'{base}: plan {goal_p:.3g} true {goal_t:.3g}')
  return dict(xs=xs, xt=xt, us=us, cfs=cfs, cft=cft, dp=dp, dt=dtr, labels=labels, rows=rows)


if __name__ == '__main__':
  a = sys.argv[1:]
  main(a[0], int(a[1]), a[2], a[3], video='--no-video' not in a)
