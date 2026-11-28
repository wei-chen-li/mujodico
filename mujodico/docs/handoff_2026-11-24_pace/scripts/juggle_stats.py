"""Reliability of SOLVED cube-lift plans (true law): drop events (cube held -> not held while above 1 cm, then falls
>= 1 cm), wrist-z reversals (direction changes with >= 1 cm swing), grip open-close cycles (min jaw command crosses the
cube face +- 3 mm), held fraction while lifted, peak cube speed.  usage: juggle_stats.py <dir> <label,...> <a:b>"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, mujoco, jax
jax.config.update('jax_enable_x64', True)
import plan_check as PC, closure as CL, bench_tasks as T
from simtools import sim_true, metric
D, labs = sys.argv[1], sys.argv[2].split(','); a, b = (int(v) for v in sys.argv[3].split(':')); TASK = sys.argv[4] if len(sys.argv) > 4 else 'GripperCubeLift'
def reversals(z, amp=0.01):
  n = 0; ext = z[0]; dirn = 0
  for v in z[1:]:
    if dirn >= 0 and v > ext: ext = v; dirn = 1 if v - z[0] > 0 else dirn
    if dirn <= 0 and v < ext: ext = v
    if dirn == 1 and ext - v >= amp: n += 1; dirn = -1; ext = v
    elif dirn == -1 and v - ext >= amp: n += 1; dirn = 1; ext = v
    elif dirn == 0 and abs(v - z[0]) >= amp: dirn = 1 if v > z[0] else -1; ext = v
  return n
for lab in labs:
  for s in range(a, b):
    p = os.path.join(D, f'{lab}_{TASK}_{s}.npz')
    if not os.path.exists(p): continue
    t = T.TASKS[TASK](s); m = t.model; o = CL.Closure(t).O[0]
    us = np.load(p)['us']; X = sim_true(t, us); r = metric(t, X[-1])
    if r >= 0.01: continue
    qa = m.jnt_qposadr[m.joint('cubeA').id]; va = m.nq + m.jnt_dofadr[m.joint('cubeA').id]; wz = m.jnt_qposadr[m.joint('wz').id]
    d = mujoco.MjData(m); held = []
    for k in range(len(X)):
      d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
      n2 = [g[1] for g in PC._gaps(m, d, o['geoms'], o['obj_geoms']) if g[0] < 0.002]
      held.append(any(np.dot(n2[i], n2[j]) < -0.5 for i in range(len(n2)) for j in range(i + 1, len(n2))))
    held = np.array(held); z = X[:, qa + 2] - X[0, qa + 2]
    drops = 0; k = 1
    while k < len(X):
      if held[k - 1] and not held[k] and z[k] > 0.01:
        k2 = k
        while k2 < len(X) and not held[k2]: k2 += 1
        if z[k - 1] - z[min(k2, len(X) - 1)] >= 0.01 or z[k - 1] - z[k:k2].min(initial=z[k - 1]) >= 0.01: drops += 1
        k = k2
      k += 1
    names = [m.actuator(i).name for i in range(m.nu)]; off = np.asarray(t.u_offset)
    g = np.minimum(us[:, names.index('a_grip')] + off[names.index('a_grip')], us[:, names.index('a_grip_r')] + off[names.index('a_grip_r')])
    closed = g < 0.025 - 0.003; opened = g > 0.025 + 0.003
    cyc = 0; state = None
    for c, o_ in zip(closed, opened):
      if c and state == 'open': cyc += 1
      if c: state = 'closed'
      elif o_ and state == 'closed': state = 'open'
    lifted = z > 0.01
    print(json.dumps(dict(lab=lab, seed=s, metric=round(r, 4), drops=drops, wrist_reversals=reversals(X[:, wz]),
                          grip_reclose=cyc, held_while_lifted=round(float(held[lifted].mean()), 2) if lifted.any() else None,
                          vmax=round(float(np.linalg.norm(X[:, va:va + 3], axis=1).max()), 2))), flush=True)
