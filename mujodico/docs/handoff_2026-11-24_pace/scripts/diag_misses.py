"""Batch mechanics of plans: first step a pad is within 5 mm, jaw openings then (vs the 2.5 cm half-width + pad needed to
straddle), straddle ever (opposed within 5 mm), held fraction, final height error and final speed (metric split).
usage: diag_misses.py <plan_dir> <label,label,...> <seed list a:b> [miss-only rows file]"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, mujoco, jax
jax.config.update('jax_enable_x64', True)
import plan_check as PC, closure as CL, bench_tasks as T
from simtools import sim_true, metric
D, labs = sys.argv[1], sys.argv[2].split(','); a, b = (int(v) for v in sys.argv[3].split(':')); TASK = sys.argv[4] if len(sys.argv) > 4 else 'GripperCubeLift'
for lab in labs:
  for s in range(a, b):
    p = os.path.join(D, f'{lab}_{TASK}_{s}.npz')
    if not os.path.exists(p): continue
    t = T.TASKS[TASK](s); m = t.model; C = CL.Closure(t); o = C.O[0]
    us = np.load(p)['us']; X = sim_true(t, us); r = metric(t, X[-1])
    if r < 0.01: continue
    qa = m.jnt_qposadr[m.joint('cubeA').id]; va = m.nq + m.jnt_dofadr[m.joint('cubeA').id]
    jl, jr = (m.jnt_qposadr[m.joint(j).id] for j in ('jl', 'jr')); d = mujoco.MjData(m)
    k_near = None; strad = None; held = 0; one_side = 0
    for k in range(len(X)):
      d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
      gp = PC._gaps(m, d, o['geoms'], o['obj_geoms'])
      near = [g[1] for g in gp if g[0] < 0.005]
      if near and k_near is None: k_near = k
      opp = any(np.dot(near[i], near[j]) < -0.5 for i in range(len(near)) for j in range(i + 1, len(near)))
      if opp and strad is None: strad = k
      if near and not opp: one_side += 1
      n2 = [g[1] for g in gp if g[0] < 0.002]
      held += any(np.dot(n2[i], n2[j]) < -0.5 for i in range(len(n2)) for j in range(i + 1, len(n2)))
    z = X[-1, qa + 2] - X[0, qa + 2]; v = np.linalg.norm(X[-1, va:va + 3])
    Qm = np.asarray(t.metric_Q); e = X[-1] - np.asarray(t.x_goal)
    vel_part = float(sum(Qm[i, i] * e[i] ** 2 for i in range(va, va + 6)))
    print(json.dumps(dict(lab=lab, seed=s, metric=round(r, 3), k_near=k_near, jaws_at_near=None if k_near is None else [round(X[k_near, jl], 3), round(X[k_near, jr], 3)],
                          k_straddle=strad, steps_one_sided=one_side, held_steps=held, final_dz=round(z, 3), final_speed=round(v, 2),
                          vel_part=round(vel_part, 3), lateral_shift=round(float(np.linalg.norm(X[-1, qa:qa + 2] - X[0, qa:qa + 2])), 3))), flush=True)
