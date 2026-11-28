"""Grasped-stack misses: add a wrist-z clearance bump c over [k_lift, T - tail) (smooth 4-step ramps), back to the plan for the last
'tail' steps; true-law metric / held metric / B moved.  Tests whether the miss is only zero clearance at B's edge."""
import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from simtools import sim_true
from mujodico.examples.methods import util
T = M.T
d, lab, task, seeds = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(',')]
for s in seeds:
  t = T.TASKS[task](s); m = t.model
  us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us']; N = len(us); X = sim_true(t, us)
  a = m.joint('cubeA').qposadr[0]; b = m.joint('cubeB').qposadr[0]
  Qm = np.asarray(getattr(t, 'metric_Q', t.Q)); g = np.asarray(t.x_goal)
  met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
  kl = int(np.argmax(X[:, a + 2] - X[0, a + 2] > 0.005))
  res = [f'plan {met(X[-1]):.3f}']
  for tail in (8, 14):
    for c in (0.01, 0.02, 0.03, 0.05):
      bump = np.zeros(N)
      for k in range(N):
        up = np.clip((k - kl) / 4, 0, 1); dn = np.clip((N - tail - k) / 4, 0, 1)
        bump[k] = c * min(up, dn)
      U = us.copy(); U[:, 2] += bump; Y = sim_true(t, U)
      held = max(met(x) for x in Y[-6:])
      res.append(f'c{100*c:.0f} tail{tail}: {met(Y[-1]):.3f}/h{held:.3f}/B{1e3*np.linalg.norm(Y[-1,b:b+2]-Y[0,b:b+2]):.0f}')
  print(f'{lab} s{s} (lift k {kl}): ' + ' | '.join(res), flush=True)
