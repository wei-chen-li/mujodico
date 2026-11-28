"""Why is the capsule easier than the cube?  Offline checks (2026-11-25, after FA-1).
O1 first touch + stall class of stored plans (true law): first step a pad is within 2 mm of cube A: push-normal
   vertical (top) or not (side), pad height relative to the object centre; object translation / tilt / yaw change over the
   next 0.5 s; straddle ever; class (A no touch, B-top, B-side, D/E straddled, solved).
O2 one-sided push response (true law, scripted): wrist at grasp height, one pad 1 cm off the object's side, wrist moves
   3 cm toward the object in 1 s (jaws open), then holds 0.5 s.  Object translation, tilt (body z axis from vertical) and
   yaw change; per object variant.
O3 wrist floor: share of plan steps with the wrist z within 2 mm of its lower limit (PAD_LOW), true rollouts.
usage: mech_capsule.py o1 <plan_dir> <out.jsonl> <Task:label,label> [...] | o2 <out.jsonl> | o3 <plan_dir> <out.jsonl> <Task:label,...>"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, mujoco, jax
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, closure as CL, plan_check as PC, witnesses as W
from simtools import sim_true, metric, keyframes


def tilt_deg(q):   # angle of the body z axis from vertical
  w, x, y, z = q
  zz = 1 - 2 * (x * x + y * y)
  return float(np.degrees(np.arccos(np.clip(zz, -1, 1))))


def yaw_of(q):
  w, x, y, z = q
  return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def center_z(t):
  name = type(t).__name__
  if 'Capsule' in name: return T.CAP_R + T.CAP_HL
  return getattr(type(t), 'PED', 0.0) + getattr(type(t), 'HZ', T.CUBE_H)


def o1(D, out, specs):
  for spec in specs:
    task, labs = spec.split(':')
    for lab in labs.split(','):
      for s in range(40):
        p = os.path.join(D, f'{lab}_{task}_{s}.npz')
        if not os.path.exists(p): continue
        t = T.TASKS[task](s); m = t.model; o = CL.Closure(t).O[0]; us = np.load(p)['us']
        X = sim_true(t, us); r = metric(t, X[-1]); d = mujoco.MjData(m)
        qa = m.jnt_qposadr[m.joint('cubeA').id]; cz = X[0, qa + 2]
        kt = None; nz = None; hz_rel = None; strad = None; one_side = []
        for k in range(len(X)):
          d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
          gp = PC._gaps(m, d, o['geoms'], o['obj_geoms'])
          near = [(g[1], o['geoms'][i]) for i, g in enumerate(gp) if g[0] < 0.002]
          if near and kt is None:
            kt = k; nz = max(abs(float(n[2])) for n, _ in near)
            hz_rel = float(np.mean([d.geom(gn).xpos[2] for _, gn in near]) - X[k, qa + 2])
          opp = any(np.dot(near[i][0], near[j][0]) < -0.5 for i in range(len(near)) for j in range(i + 1, len(near)))
          if opp and strad is None: strad = k
          if near and not opp: one_side.append(max(abs(float(n[2])) for n, _ in near))
        resp = None
        if kt is not None:
          k2 = min(kt + 10, len(X) - 1)
          resp = dict(dxy_mm=round(float(np.linalg.norm(X[k2, qa:qa + 2] - X[kt, qa:qa + 2])) * 1e3, 1),
                      dz_mm=round(float(X[k2, qa + 2] - X[kt, qa + 2]) * 1e3, 1),
                      tilt_deg=round(max(tilt_deg(X[k, qa + 3:qa + 7]) for k in range(kt, k2 + 1)), 1),
                      dyaw_deg=round(float(np.degrees(abs(yaw_of(X[k2, qa + 3:qa + 7]) - yaw_of(X[kt, qa + 3:qa + 7])))), 1))
        if r < 0.01: cls = 'solved'
        elif kt is None: cls = 'A'
        elif strad is None: cls = 'B-top' if np.median(one_side) > 0.7 else 'B-side'
        else: cls = 'D/E'
        row = dict(task=task, lab=lab, seed=s, metric=round(r, 4), cls=cls, k_touch=kt, touch_top=None if nz is None else bool(nz > 0.7),
                   touch_height_rel_mm=None if hz_rel is None else round(hz_rel * 1e3, 1), k_straddle=strad, resp=resp,
                   max_tilt_deg=round(max(tilt_deg(x[qa + 3:qa + 7]) for x in X), 1))
        print(json.dumps(row), flush=True)
        with open(out, 'a') as fh: fh.write(json.dumps(row) + '\n')


def o2(out, only=None):
  for name in ('GripperCubeLift', 'GripperCapsuleLift', 'GripperTallBoxLift', 'GripperCubeRaisedLift', 'GripperCubeNarrowLift', 'GripperCapsuleLiftWide', 'GripperCubeRaisedWideLift', 'GripperCubeRockLift'):
    if only and name not in only: continue
    for s in range(3):
      t = T.TASKS[name](s); m = t.model; qa = m.jnt_qposadr[m.joint('cubeA').id]
      pa = t.x_0[qa:qa + 3]; q0 = t.x_0[qa + 3:qa + 7]; ya = yaw_of(q0)
      ya = (ya + np.pi / 4) % (np.pi / 2) - np.pi / 4 if 'Capsule' not in name else 0.0
      zc = center_z(t); zg = zc + 0.035
      # jaw axis = wrist y; put the wrist so the RIGHT pad (-y side) sits 1 cm outside the object's +y face... use the left pad:
      # wrist offset along the jaw axis so the left pad (at +y of the wrist, +q_jaw + pr) is 1 cm from the object's -y face
      half = 0.025
      ey = np.array([-np.sin(ya), np.cos(ya)])
      off = -(half + 0.01 + 0.04 + 0.006)   # wrist centre on the -y side: left pad inner face at wrist + 0.04
      start = pa[:2] + off * ey; end = start + 0.03 * ey
      top = zc * 2 if 'Capsule' in name else getattr(type(t), 'PED', 0) + 2 * getattr(type(t), 'HZ', T.CUBE_H)
      kf = [(0.6, dict(a_wx=start[0], a_wy=start[1], a_wz=max(0.12, top + 0.07), a_wrz=ya)), (1.0, dict(a_wz=zg)),
            (2.0, dict(a_wx=end[0], a_wy=end[1])), (2.45, {})]
      us = keyframes(t, kf)
      X = sim_true(t, us); k0 = int(1.0 / t.model.opt.timestep)
      row = dict(task=name, seed=s, dxy_mm=round(float(np.linalg.norm(X[-1, qa:qa + 2] - X[k0, qa:qa + 2])) * 1e3, 1),
                 dz_mm=round(float(X[-1, qa + 2] - X[k0, qa + 2]) * 1e3, 1),
                 max_tilt_deg=round(max(tilt_deg(x[qa + 3:qa + 7]) for x in X[k0:]), 1),
                 final_tilt_deg=round(tilt_deg(X[-1, qa + 3:qa + 7]), 1),
                 dyaw_deg=round(float(np.degrees(abs(yaw_of(X[-1, qa + 3:qa + 7]) - yaw_of(X[k0, qa + 3:qa + 7])))), 1))
      print(json.dumps(row), flush=True)
      with open(out, 'a') as fh: fh.write(json.dumps(row) + '\n')


def o3(D, out, specs):
  for spec in specs:
    task, labs = spec.split(':')
    for lab in labs.split(','):
      fl = []
      for s in range(40):
        p = os.path.join(D, f'{lab}_{task}_{s}.npz')
        if not os.path.exists(p): continue
        t = T.TASKS[task](s); m = t.model; w = m.jnt_qposadr[m.joint('wz').id]
        X = sim_true(t, np.load(p)['us']); lo = m.jnt_range[m.joint('wz').id][0]
        fl.append(dict(seed=s, at_floor=float(np.mean(X[:, w] < lo + 0.002)), below=float(np.mean(X[:, w] < lo - 1e-4)), min_gap_mm=round(float(X[:, w].min() - lo) * 1e3, 1)))
      row = dict(task=task, lab=lab, n=len(fl), at_floor_mean=round(float(np.mean([f['at_floor'] for f in fl])), 3) if fl else None,
                 runs_touching_floor=sum(f['at_floor'] > 0 for f in fl), min_gap_mm_median=float(np.median([f['min_gap_mm'] for f in fl])) if fl else None)
      print(json.dumps(row), flush=True)
      with open(out, 'a') as fh: fh.write(json.dumps(row) + '\n')


if __name__ == '__main__':
  c = sys.argv[1]
  if c == 'o1': o1(sys.argv[2], sys.argv[3], sys.argv[4:])
  elif c == 'o2': o2(sys.argv[2], sys.argv[3:])
  elif c == 'o3': o3(sys.argv[2], sys.argv[3], sys.argv[4:])
