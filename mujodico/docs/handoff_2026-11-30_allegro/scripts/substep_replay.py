"""Replay stored plans under the true law at finer time steps (dt/n, each control held n steps): is a plan's outcome a
time-discretization artifact?  usage: substep_replay.py <n list e.g. 1,2,4> <label:task:seed> ..."""
import os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np, mujoco
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks as TT
from simtools import sim_true, metric
P = os.environ.get('PLANS', os.path.join(D, 'handoff_2026-11-29_tools/results/gpu/plans'))
ns = [int(v) for v in sys.argv[1].split(',')]

_FC = {}
def fine(cls, n):
  if (cls.__name__, n) in _FC:
    return _FC[(cls.__name__, n)]
  class _F(cls):
    DT = cls.DT / n
    if hasattr(cls, 'HORIZON'):
      HORIZON = cls.HORIZON * n
    def __init__(self, seed=0):
      super().__init__(seed)
      if os.environ.get('FIX_TC'):   # keep the coarse-dt contact softness: solref timeconst >= FIX_TC everywhere (REFSAFE clamps to 2 dt)
        tc = float(os.environ['FIX_TC']); m_ = self.model
        for arr in (m_.geom_solref, m_.jnt_solref, m_.eq_solref, m_.dof_solref, m_.pair_solref):
          if arr.size: arr[:, 0] = np.maximum(arr[:, 0], tc)
        m_.opt.o_solref[0] = max(m_.opt.o_solref[0], tc)
  _F.__name__ = _F.__qualname__ = f'{cls.__name__}_dt{n}'
  _FC[(cls.__name__, n)] = T.register(_F)
  return _FC[(cls.__name__, n)]

for spec in sys.argv[2:]:
  lab, task, s = spec.split(':'); s = int(s)
  us = np.load(os.path.join(P, f'{lab}_{task}_{s}.npz'))['us']
  base = T.TASKS[task]
  tool = next((v for k, v in TT.TOOLS.items() if task.startswith(k)), 'bar')
  out = []
  for n in ns:
    t = T.TASKS[task](s) if n == 1 else fine(base, n)(s)
    m = t.model
    assert abs(m.opt.timestep - base.DT / n) < 1e-12, (m.opt.timestep, base.DT / n)
    X = sim_true(t, np.repeat(us, n, 0))
    ok = np.isfinite(X).all()
    fr = [j for j in range(m.njnt) if m.jnt_type[j] == 0]
    vmax = max(np.linalg.norm(X[:, m.nq + m.jnt_dofadr[j]:][:, :3], axis=1).max() for j in fr) if ok else np.inf
    pmax = max(np.abs(X[:, m.jnt_qposadr[j]:][:, :2]).max() for j in fr) if ok else np.inf
    out.append(f'dt/{n}: metric {metric(t, X[-1]) if ok else np.inf:.4f} vmax {vmax:6.1f} m/s |xy|max {pmax:6.2f} m')
  print(f'{lab:4s} {task:26s} s{s}: ' + ' | '.join(out), flush=True)
