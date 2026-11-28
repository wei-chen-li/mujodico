"""Per-step view of a cube-lift plan under the true law: cube height/speed, per-pad gap and push normal, held flag."""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, mujoco, plan_check as PC, closure as CL, bench_tasks as T
from simtools import sim_true
name, seed, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
t = T.TASKS[name](seed); m = t.model; C = CL.Closure(t); o = C.O[0]
us = np.load(path)['us']; X = sim_true(t, us); d = mujoco.MjData(m)
a = m.jnt_qposadr[m.joint(o['name']).id]; va = m.nq + m.jnt_dofadr[m.joint(o['name']).id]
jl, jr = (m.jnt_qposadr[m.joint(j).id] for j in ('jl', 'jr'))
for k in range(len(X)):
  d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
  gp = PC._gaps(m, d, o['geoms'], o['obj_geoms'])
  near = [g[1] for g in gp if g[0] < 0.002]
  held = any(np.dot(near[i], near[j]) < -0.5 for i in range(len(near)) for j in range(i + 1, len(near)))
  print(f"k{k:2d} z {X[k,a+2]-X[0,a+2]:+.3f} v {np.linalg.norm(X[k,va:va+3]):.2f} jaws {X[k,jl]:.3f}/{X[k,jr]:.3f} gaps_mm "
        + ' '.join(f"{g[0]*1e3:5.1f}" for g in gp) + ' n ' + ' '.join(f"({g[1][0]:+.1f},{g[1][1]:+.1f},{g[1][2]:+.1f})" for g in gp) + f" {'HELD' if held else ''}")
