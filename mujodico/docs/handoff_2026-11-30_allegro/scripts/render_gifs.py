"""Render stored plans as GIFs (true-law rollout + 10 steps holding the last command, to show persistence).
usage (repo root): MUJOCO_GL=egl render_gifs.py <out dir> <spec json>
spec: list of {name, dir, label, task, seed, obj, caption}"""
import os, sys, json
os.environ['JAX_PLATFORMS'] = 'cpu'
H = 'mujodico/docs'
for d_ in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
           'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
           'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts', 'handoff_2026-11-29_local/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(H, d_))
import numpy as np, mujoco, imageio
from PIL import Image, ImageDraw
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, tool_tasks  # noqa
from simtools import sim_true

out, spec = sys.argv[1], json.load(open(sys.argv[2]))
os.makedirs(out, exist_ok=True)
W, Hh, EXTRA = 360, 270, 10
for sp in spec:
  t = T.TASKS[sp['task']](sp['seed']); m = t.model
  us = np.load(os.path.join(sp['dir'], f"{sp['label']}_{sp['task']}_{sp['seed']}.npz"))['us']
  nf = int(sp.get('fine', 1))   # 2026-11-30: replay the plan at dt / nf (controls held), the time-refinement test
  if nf > 1:
    base = T.TASKS[sp['task']]; nm = f"{base.__name__}_gif{nf}"
    if nm not in T.TASKS:
      attrs = {'DT': base.DT / nf}
      if hasattr(base, 'HORIZON'): attrs['HORIZON'] = base.HORIZON * nf
      def __init__(self, seed=0, _b=base): _b.__init__(self, seed)
      attrs['__init__'] = __init__; T.register(type(nm, (base,), attrs))
    t = T.TASKS[nm](sp['seed']); m = t.model; us = np.repeat(us, nf, 0)
  us = np.concatenate([us, np.repeat(us[-1:], EXTRA * nf, 0)]); X = sim_true(t, us)
  d = mujoco.MjData(m); r = mujoco.Renderer(m, Hh, W)
  cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  d0 = mujoco.MjData(m); d0.qpos[:] = X[0, :m.nq]; mujoco.mj_forward(m, d0)   # 2026-11-29: aim at the joint's BODY (works for slide joints)
  look = np.array(d0.xpos[m.jnt_bodyid[m.joint(sp['obj']).id]]); look[2] += sp.get('dz', 0.04)
  if 'look_b' in sp:   # stack: look between A and B
    ob = m.jnt_qposadr[m.joint(sp['look_b']).id]; look = 0.5 * (X[0, oa:oa + 3] + X[0, ob:ob + 3]); look[2] += 0.04
  cam.lookat[:] = look; cam.distance = sp.get('dist', 0.45); cam.azimuth = sp.get('az', 135); cam.elevation = sp.get('el', -22)
  opt = mujoco.MjvOption()
  for g in range(6): opt.geomgroup[g] = 1 if g < 3 else 0   # hide collision helper spheres (group 3)
  frames = []
  N = len(us) - EXTRA * nf
  EXTRA_ = EXTRA
  for k in range(len(X)):
    d.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, d)
    r.update_scene(d, camera=cam, scene_option=opt)
    im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
    tag = f"t={k * float(m.opt.timestep):.2f}s" + ("  (holding last command)" if k > N else "")
    dr.rectangle([0, 0, W, 16], fill=(0, 0, 0)); dr.text((4, 2), f"{sp['caption']}  {tag}", fill=(255, 255, 255))
    frames.append(np.asarray(im)) if (nf == 1 or k % nf == 0) else None
  frames += [frames[-1]] * 8   # pause at the end
  imageio.mimsave(os.path.join(out, sp['name'] + '.gif'), frames, duration=0.06, loop=0)
  print('wrote', sp['name'], len(frames), 'frames', flush=True)
