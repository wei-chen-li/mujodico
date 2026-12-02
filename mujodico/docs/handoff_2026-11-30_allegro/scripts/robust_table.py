"""Per arm: coarse solves (row true_goal < 0.01) and ROBUST solves (the plan's open-loop replay at dt/2 also < 0.01; rows with
JUDGE_FINE carry fine_goal, others are replayed here).  usage: robust_table.py LABEL[:TASK] ...  (results/gpu/g.jsonl, plans/)"""
import os, sys, json
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks
from simtools import sim_true, metric
R = os.environ.get('RES', os.path.join(D, 'handoff_2026-11-30_allegro/results/gpu'))
_FC = {}
def fine(cls, n=2):
  if (cls.__name__, n) not in _FC:
    attrs = {'DT': cls.DT / n}
    if hasattr(cls, 'HORIZON'): attrs['HORIZON'] = cls.HORIZON * n
    def __init__(self, seed=0):
      super(_F, self).__init__(seed)
      if os.environ.get('FIX_TC'):   # keep the planning dt's contact softness at the finer step (REFSAFE clamps tc to 2 dt)
        tc = float(os.environ['FIX_TC']); m_ = self.model
        for arr in (m_.geom_solref, m_.jnt_solref, m_.eq_solref, m_.dof_solref, m_.pair_solref):
          if arr.size: arr[:, 0] = np.maximum(arr[:, 0], tc)
    attrs['__init__'] = __init__
    _F = type(f'{cls.__name__}_rt{n}', (cls,), attrs); _FC[(cls.__name__, n)] = T.register(_F)
  return _FC[(cls.__name__, n)]
def held_fine(t, X, K=5):
  """the judge's JUDGE_FINE key with HELD_SEL=K, HELD_ROBOT=1: max over the last K+1 coarse-grid states of the success metric
  + sum_j c_j qvel_j^2 over actuated joints (c 1 slide, 0.1 hinge)"""
  m = t.model; d = []; w = []
  for a in range(m.nu):
    j = int(m.actuator_trnid[a, 0])
    if int(m.jnt_type[j]) in (2, 3):
      d.append(m.nq + int(m.jnt_dofadr[j])); w.append(1.0 if int(m.jnt_type[j]) == 2 else 0.1)
  d = np.array(d); w = np.array(w)
  if os.environ.get('POS_ONLY') == '1':   # pose part of the task metric only (positions / orientations, no at-rest velocities)
    MQ = np.asarray(getattr(t, 'metric_Q', t.Q)).copy(); MQ[m.nq:, :] = 0; MQ[:, m.nq:] = 0
    from mujodico.examples.methods import util
    return max(float(util.state_cost(MQ, np.asarray(t.x_goal), x, t.quaternion_w_idxs)) for x in X[-K - 1:])
  if os.environ.get('OBJ_ONLY') == '1':   # the TASK success metric held over the window (no robot-at-rest selection term)
    return max(metric(t, x) for x in X[-K - 1:])
  return max(metric(t, x) + float(np.sum(w * x[d] ** 2)) for x in X[-K - 1:])
rows = {}
if __name__ != '__main__':
  pass
for l in open(os.path.join(R, 'g.jsonl')):
  r = json.loads(l); rows[(r['label'], r['task'], r['seed'])] = r
for spec in sys.argv[1:]:
  lab, task = (spec.split(':') + [None])[:2]
  sel = sorted((k, r) for k, r in rows.items() if k[0] == lab and (task is None or k[1] == task))
  n = len(sel); cs = 0; rs = 0; near = 0; det = []
  for (l_, t_, s), r in sel:
    c = r['true_goal']
    f = r.get('fine_goal')
    if f is None or f < 0 or os.environ.get('OBJ_ONLY') == '1' or os.environ.get('POS_ONLY') == '1':
      pf = os.path.join(R, 'plans', f'{l_}_{t_}_{s}.npz')
      if os.path.exists(pf) and c < 0.05:
        tf = fine(T.TASKS[t_])(s); X = sim_true(tf, np.repeat(np.load(pf)['us'], 2, 0)); f = held_fine(tf, X[::2])
      else:
        f = np.nan
    cs += c < 0.01; rs += (c < 0.01) and (f < 0.01); near += (c < 0.05) and (0.01 <= max(c, f) < 0.05)
    det.append(f's{s}:{c:.3f}/{f:.3f}')
  print(f'{lab:6s} {task or "":24s} n {n:2d} | coarse solves {cs:2d} | ROBUST (dt/2 < 0.01 too) {rs:2d} | near (< 0.05) {near:2d} | ' + ' '.join(det), flush=True)
