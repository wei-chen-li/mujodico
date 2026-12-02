"""Scripted witness (keyframes, absolute targets) of each task, built at dt and replayed at dt/2, dt/4 with the same keyframes
(controls interpolated at each resolution): which dt is converged?  usage: witness_dt.py Task1 Task2 ..."""
import os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks, witnesses as W
from simtools import sim_true, metric
_FC = {}
def fine(cls, n):
  if (cls.__name__, n) not in _FC:
    class _F(cls):
      DT = cls.DT / n; HORIZON = cls.HORIZON * n
      def __init__(self, seed=0):
        super().__init__(seed)
    _F.__name__ = _F.__qualname__ = f'{cls.__name__}_w{n}'
    _FC[(cls.__name__, n)] = T.register(_F)
  return _FC[(cls.__name__, n)]
for name in sys.argv[1:]:
  base = T.TASKS[name]; wf = W.WITNESS.get(name)
  out = []
  for n in (1, 2, 4):
    t = base(0) if n == 1 else fine(base, n)(0)
    try:
      us = wf(t) if wf else t.witness()
    except Exception as e:
      out.append(f'dt/{n}: witness failed {e!r:.60}'); continue
    X = sim_true(t, us)
    out.append(f'dt/{n}: {metric(t, X[-1]):.4f}')
  print(f'{name:22s} ' + ' | '.join(out), flush=True)
