import os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np, mujoco, time
import bench_tasks as T, mech_tasks, diag_tasks as DTk, fix_tasks, tool_tasks, clean_tasks as C
from simtools import sim_true, metric
for name in sys.argv[1:]:
  for s in (0, 1):
    t = T.TASKS[name](s); m = t.model
    d = mujoco.MjData(m); d.qpos[:] = t.x_0[:m.nq]; mujoco.mj_forward(m, d)
    X0 = sim_true(t, np.zeros((t.horizon, m.nu)))
    t0 = time.time(); us = t.witness(); X = sim_true(t, us)
    a = m.jnt_qposadr[m.joint('cbar').id]
    print(f'{name:22s} s{s} dt {m.opt.timestep} H {t.horizon} ncon(start) {d.ncon} | zero-u metric {metric(t, X0[-1]):.4f} (x0 {metric(t, t.x_0):.4f}), bar z drift {1e3*(X0[-1,a+2]-X0[0,a+2]):.1f} mm | witness {metric(t, X[-1]):.4f} ({time.time()-t0:.0f}s) max obj speed {np.linalg.norm(X[:, m.nq+m.jnt_dofadr[m.joint("cbar").id]:][:, :3],axis=1).max():.2f}', flush=True)
