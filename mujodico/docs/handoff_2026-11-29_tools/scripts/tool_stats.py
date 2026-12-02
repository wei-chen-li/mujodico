"""Per stored plan (true-law replay): min thumb / finger gap to the tool (any collision geom of the tool body), pinch steps
(thumb AND a finger < 2 mm), tool max/final lift and xy travel, wrist travel.  usage: tool_stats.py <plans dir> <label> <task> <seeds a,b,..|all>"""
import os, sys, glob
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts'):
  sys.path.insert(0, os.path.join(R, p))
import numpy as np, mujoco
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks as TT
from simtools import sim_true, metric
d, lab, task = sys.argv[1:4]
base = next(n for n in TT.TOOLS if task.startswith(n)); tool = TT.TOOLS[base]
if sys.argv[4] == 'all':
  seeds = sorted(int(f.rsplit('_', 1)[1][:-4]) for f in glob.glob(os.path.join(d, f'{lab}_{task}_*.npz')))
else:
  seeds = [int(v) for v in sys.argv[4].split(',')]
for s in seeds:
  f = os.path.join(d, f'{lab}_{task}_{s}.npz')
  if not os.path.exists(f): continue
  t = T.TASKS[task](s); m = t.model; dd = mujoco.MjData(m); ft = np.zeros(6); b = m.body(tool).id
  tg = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
  tips = {n: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == n and (m.geom_contype[g] or m.geom_conaffinity[g])]
          for n in ('th_tip', 'ff_tip', 'mf_tip', 'rf_tip')}
  us = np.load(f)['us']; X = sim_true(t, us); a = m.jnt_qposadr[m.joint(tool).id]; w = m.jnt_qposadr[m.joint('wx').id]
  G = []
  for k in range(len(X)):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd)
    G.append([1e3 * min(mujoco.mj_geomDistance(m, dd, gg, h, 0.5, ft) for gg in tips[n] for h in tg) for n in tips])
  G = np.array(G); pin = (G[:, 0] < 2) & (G[:, 1:].min(1) < 2)
  z = 1e3 * (X[:, a + 2] - X[0, a + 2]); xy = 1e3 * np.linalg.norm(X[-1, a:a + 2] - X[0, a:a + 2])
  wt = 1e3 * np.linalg.norm(X[:, w:w + 3] - X[0, w:w + 3], axis=1)
  print(f'{lab} {task} s{s}: metric {metric(t, X[-1]):.4f} | min gap th {G[:, 0].min():5.1f} fingers {G[:, 1:].min():5.1f} mm | '
        f'pinch steps {int(pin.sum()):3d} | tool lift max {z.max():6.1f} end {z[-1]:6.1f} xy {xy:5.1f} mm | wrist travel max {wt.max():5.0f} mm', flush=True)
