"""Generic held / persistence check of stored plans (any task): metric at T, held metric (max over the last K+1 states),
persist metric (K more steps with the last command held).  usage (repo root): persist_generic.py <plans dir> <label> <task> <a:b>"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import numpy as np
import mechlib as M
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-27_diag', 'scripts'))
import diag_tasks  # noqa
sys.path.insert(0, HERE)
import fix_tasks  # noqa
from simtools import sim_true
from mujodico.examples.methods import util
T = M.T; K = 5
d, lab, task, rng = sys.argv[1:5]; a_, b_ = map(int, rng.split(':'))
for s in range(a_, b_):
  f = os.path.join(d, f'{lab}_{task}_{s}.npz')
  if not os.path.exists(f):
    continue
  t = T.TASKS[task](s); us = np.load(f)['us']; X = sim_true(t, us)
  Qm = np.asarray(getattr(t, 'metric_Q', t.Q)); g = np.asarray(t.x_goal)
  met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
  Xp = sim_true(t, np.repeat(us[-1:], t.horizon, 0), x0=X[-1])
  print(f'{lab} s{s}: metric@T {met(X[-1]):.4f} held {max(met(x) for x in X[-K-1:]):.4f} persist {max(met(x) for x in Xp[:K+1]):.4f}', flush=True)
