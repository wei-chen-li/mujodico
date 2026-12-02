"""Witness controls of a clean task built at dt, replayed (held) at dt/2: transfer under time refinement."""
import os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks, clean_tasks as C
from simtools import sim_true, metric
def mk(base, dt):
  class _V(base):
    DT = dt
    def __init__(self, seed=0): super().__init__(seed)
  _V.__name__ = _V.__qualname__ = f'{base.__name__}X{int(dt*1e4)}'; return T.register(_V)
for base in (C.AllegroCBarLift, C.AllegroCBarPush):
  V = {dt: mk(base, dt) for dt in (0.04, 0.02, 0.01)}
  for s in range(4):
    row = []
    for dt, dt2 in ((0.04, 0.02), (0.02, 0.01)):
      t = V[dt](s); us = t.witness(); X = sim_true(t, us); t2 = V[dt2](s); X2 = sim_true(t2, np.repeat(us, 2, 0))
      row.append(f'built@{dt}: {metric(t, X[-1]):.4f} -> @{dt2}: {metric(t2, X2[-1]):.4f}')
    print(f'{base.__name__:16s} s{s}: ' + ' | '.join(row), flush=True)
