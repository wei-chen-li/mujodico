"""Re-roll saved controls under the contact-only law (old) and the full constraint law
(new: joint limits applied).  usage: lawcheck.py <out.jsonl> <glob of npz> [<rows jsonl>...]"""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wvcp import make_task, cost, metric_Q
from mujodico.examples.methods import IppasLiftedMultipleShooting
out = open(sys.argv[1], 'a'); files = sorted(glob.glob(sys.argv[2]))
M = {}
def roll(task, x0, us, full):
  k = (task.__class__.__name__, full)
  if k not in M:
    M[k] = IppasLiftedMultipleShooting(task); M[k].full_law_rollout = full
  else: M[k].update(task)
  return M[k].rollout(x0, us, 0.0)[0]
def viol(m, xs):
  v = 0.
  for j in range(m.njnt):
    if m.jnt_limited[j] and m.jnt_type[j] in (2, 3):
      a = m.jnt_qposadr[j]; lo, hi = m.jnt_range[j]
      v = max(v, float(np.nanmax(np.maximum(lo - xs[:, a], xs[:, a] - hi))))
  return v
for f in files:
  b = os.path.basename(f)[:-4]
  if b.startswith('fck_'):
    task = make_task('FingerCircularKnob', 0); d = np.load(f); x0, us, goal = d['x0'], d['us'], d['goal']; lab = 'nan'; T = 'FingerCircularKnob'; seed = 0
  else:
    lab, rest = b.split('_', 1); T, seed = rest.rsplit('_', 1); seed = int(seed)
    task = make_task(T, seed); d = np.load(f); us = d['us']; x0 = task.x_0; goal = task.x_goal
  xo = roll(task, x0, us, False); xn = roll(task, x0, us, True)
  row = dict(file=b, task=T, seed=seed, label=lab,
             old=cost(metric_Q(task), goal, xo[-1], task), new=cost(metric_Q(task), goal, xn[-1], task),
             old_viol=viol(task.model, xo), new_viol=viol(task.model, xn),
             maxdiff=float(np.nanmax(np.abs(xo - xn))) if np.isfinite(xo).all() else None,
             new_finite=bool(np.isfinite(xn).all()))
  print(json.dumps(row), flush=True); out.write(json.dumps(row) + '\n'); out.flush()
