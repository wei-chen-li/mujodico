"""Render stored plans as GIFs (true-law rollout + 10 steps holding the last command, to show persistence).
usage (repo root): MUJOCO_GL=egl render_gifs.py <out dir> <spec json>
spec: list of {name, dir, label, task, seed, obj, caption}"""
import os, sys, json
os.environ['JAX_PLATFORMS'] = 'cpu'
H = 'mujodico/docs'
for d_ in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
           'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
           'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts', 'handoff_2026-11-29_local/scripts', 'handoff_2026-11-29_pace/scripts'):
  sys.path.insert(0, os.path.join(H, d_))
import numpy as np, mujoco, imageio
from PIL import Image, ImageDraw
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks  # noqa
from simtools import sim_true

out, spec = sys.argv[1], json.load(open(sys.argv[2]))
os.makedirs(out, exist_ok=True)
W, Hh, EXTRA = 360, 270, 10
for sp in spec:
  t = T.TASKS[sp['task']](sp['seed']); m = t.model
  us = np.load(os.path.join(sp['dir'], f"{sp['label']}_{sp.get('file_task', sp['task'])}_{sp['seed']}.npz"))['us']
  rep = int(sp.get('rep', 1)); us = np.repeat(us, rep, 0)   # 2026-11-30: replay the same controls at dt/rep (task = <T>F2T)
  us = np.concatenate([us, np.repeat(us[-1:], EXTRA * rep, 0)])   # hold the last command
  X = sim_true(t, us)
  d = mujoco.MjData(m); r = mujoco.Renderer(m, Hh, W)
  cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  oa = m.jnt_qposadr[m.joint(sp['obj']).id]
  look = np.array(X[0, oa:oa + 3]); look[2] += sp.get('dz', 0.04)
  if 'look_b' in sp:   # stack: look between A and B
    ob = m.jnt_qposadr[m.joint(sp['look_b']).id]; look = 0.5 * (X[0, oa:oa + 3] + X[0, ob:ob + 3]); look[2] += 0.04
  cam.lookat[:] = look; cam.distance = sp.get('dist', 0.45); cam.azimuth = sp.get('az', 135); cam.elevation = sp.get('el', -22)
  opt = mujoco.MjvOption()
  for g in range(6): opt.geomgroup[g] = 1 if g < 3 else 0   # hide collision helper spheres (group 3)
  frames = []
  N = len(us) - EXTRA
  for k in range(0, len(X), rep):
    d.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, d)
    r.update_scene(d, camera=cam, scene_option=opt)
    im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
    tag = f"t={k * float(m.opt.timestep):.2f}s" + ("  (holding last command)" if k > N else "")
    dr.rectangle([0, 0, W, 16], fill=(0, 0, 0)); dr.text((4, 2), f"{sp['caption']}  {tag}", fill=(255, 255, 255))
    frames.append(np.asarray(im))
  frames += [frames[-1]] * 8   # pause at the end
  imageio.mimsave(os.path.join(out, sp['name'] + '.gif'), frames, duration=0.06, loop=0)
  print('wrote', sp['name'], len(frames), 'frames', flush=True)
