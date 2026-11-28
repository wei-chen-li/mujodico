"""Gripper-relative view of dumped iterates: where is object A in the gripper frame at each stage?
Gripper frame (wrist body): x across the pad width, y = jaw axis (left jaw +y), z up along the fingers (pads at z -45/-25 mm).
Per iterate, at selected stages: object centre in the gripper frame (mm), jaw half-openings (mm), wrist tilt from vertical,
pad gaps; class: STRADDLE if the object's centre lies between the two jaws' pad planes (|y_g| < min jaw opening + 6 mm)
and within 15 mm of the pad line in x.
usage: an_pose.py <dump.pkl> <Task> <seed> [kinds=ip,ddp0,ddp] [stages=10,20,30,40,49]"""
import sys, pickle
import numpy as np, mujoco
import mechlib as M

path, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
kinds = (sys.argv[4] if len(sys.argv) > 4 else 'ip,ddp0,ddp').split(',')
stages = [int(v) for v in (sys.argv[5] if len(sys.argv) > 5 else '10,20,30,40,49').split(',')]
t = M.T.TASKS[name](seed); m = t.model; nu = m.nu; nq = m.nq
k = M.setup(t)
PADS = [i for i, (g1, g2) in enumerate(k['names']) if g1.startswith('pad')]
a = int(m.jnt_qposadr[m.joint('cubeA').id])
jl, jr = int(m.jnt_qposadr[m.joint('jl').id]), int(m.jnt_qposadr[m.joint('jr').id])
d = mujoco.MjData(m); wb = m.body('wrist').id; ob = m.body('cubeA').id


def gframe(x):
  d.qpos[:] = x[:nq]; mujoco.mj_kinematics(m, d)
  R = d.xmat[wb].reshape(3, 3); p = d.xpos[wb]
  c = R.T @ (d.xpos[ob] - p)
  Ro = d.xmat[ob].reshape(3, 3)
  # yaw of the jaw axis relative to the object's x axis (mod 90 deg for a box), wrist tilt
  jy = R[:, 1]; yaw = np.degrees(np.arctan2(jy @ Ro[:, 1], jy @ Ro[:, 0]))
  tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
  return c, yaw, tilt


recs = pickle.load(open(path, 'rb'))
print(f'{name} s{seed}')
for rec in recs:
  if rec['kind'] not in kinds: continue
  X = rec['X']; dist, _, _ = M.kin(t, X)
  out = []
  for kk in stages:
    c, yaw, tl = gframe(X[kk]); q = (X[kk, jl], X[kk, jr])
    strad = (-(q[1] + 0.006) < c[1] < (q[0] + 0.006)) and abs(c[0]) < 0.015
    out.append(f'k{kk}: obj_g ({1e3 * c[0]:4.0f},{1e3 * c[1]:4.0f},{1e3 * c[2]:4.0f}) jaws {1e3 * q[0]:2.0f}/{1e3 * q[1]:2.0f} yaw {((yaw + 45) % 90) - 45:4.0f} tilt {tl:2.0f} gaps {np.round(1e3 * dist[kk, PADS], 0).astype(int)} {"STRAD" if strad else "-"}')
  r = float(rec['r']) if 'r' in rec else float('nan')
  print(f'{rec["kind"]:4s} {int(rec["it"]):3d} r {r:.4f} zfin {1e3 * (X[-1, a + 2] - X[0, a + 2]):5.1f}mm\n    ' + '\n    '.join(out))
