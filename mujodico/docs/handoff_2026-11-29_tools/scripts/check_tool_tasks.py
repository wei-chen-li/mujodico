"""Construct every tool_tasks variant; check clock, heavy scaling, offsets, goal/metric, zero-control true metric."""
import os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import bench_tasks as T, mech_tasks, diag_tasks as DT, fix_tasks, tool_tasks as TT
from simtools import sim_true, metric
names = sys.argv[1:] or list(TT.TOOLS)
for n in names:
  tool = TT.TOOLS[n]
  for v in ('H', 'HHeavy100', 'LiftH', 'LiftHHeavy100'):
    t = T.TASKS[n + v](0); m = t.model
    ci = DT.clock_index(m); b = m.body(tool).id
    us = np.zeros((t.horizon, m.nu))
    X = sim_true(t, us)
    print(f'{n+v:32s} H {t.horizon} nx {m.nq+m.nv} clock {ci is not None} mass {m.body_mass[b]:.3f} '
          f'off {np.abs(np.asarray(t.u_offset)).max():.3f} metric(x0) {metric(t, t.x_0):.4f} metric(zero-u, T) {metric(t, X[-1]):.4f} '
          f'Qsc {int((np.diag(t.Q)>0).sum())} rest {t.at_rest_joints}', flush=True)
