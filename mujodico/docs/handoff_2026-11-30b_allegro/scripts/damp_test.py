"""Contact damping vs grasp vibration: replay stored plans with every geom's solref dampratio set to DR (Hunt-Crossley damping
in the true law = 0.1 x MuJoCo's, so DR 1 is ~10x under-damped), at the planning dt and at dt/n.  Prints pose / velocity parts of
the held task metric (max over the last 6 coarse-grid states).  usage: damp_test.py <plans dir> <DR list> LABEL:TASK:SEED ..."""
import os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks
from simtools import sim_true
from mujodico.examples.methods import util
P = sys.argv[1]; DRS = [float(v) for v in sys.argv[2].split(',')]
_C = {}
def variant(base, n, dr):
  nm = f'{base.__name__}_dmp{n}_{str(dr).replace(".", "p")}'
  if nm not in T.TASKS:
    attrs = {'DT': base.DT / n}
    if hasattr(base, 'HORIZON'): attrs['HORIZON'] = base.HORIZON * n
    def __init__(self, seed=0, _b=base, _dr=dr):
      _b.__init__(self, seed)
      self.model.geom_solref[:, 1] = _dr
    attrs['__init__'] = __init__
    T.register(type(nm, (base,), attrs))
  return T.TASKS[nm]
def parts(t, X, K=5):
  m = t.model; MQ = np.asarray(getattr(t, 'metric_Q', t.Q)); g = np.asarray(t.x_goal)
  Qp = MQ.copy(); Qp[m.nq:, :] = 0; Qp[:, m.nq:] = 0; Qv = MQ - Qp
  pp = max(float(util.state_cost(Qp, g, x, t.quaternion_w_idxs)) for x in X[-K - 1:])
  vv = max(float(util.state_cost(Qv, g, x, t.quaternion_w_idxs)) for x in X[-K - 1:])
  return pp, vv
for spec in sys.argv[3:]:
  lab, task, s = spec.split(':'); s = int(s); base = T.TASKS[task]
  us = np.load(os.path.join(P, f'{lab}_{task}_{s}.npz'))['us']
  out = []
  for dr in DRS:
    for n in (1, 2):
      t = variant(base, n, dr)(s); X = sim_true(t, np.repeat(us, n, 0))[::n]
      pp, vv = parts(t, X); out.append(f'DR{dr:g} dt/{n}: pose {pp:.4f} vel {vv:.4f}')
  print(f'{lab} {task} s{s}: ' + ' | '.join(out), flush=True)
