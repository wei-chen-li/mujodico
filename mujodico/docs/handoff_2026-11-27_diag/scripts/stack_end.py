"""Where grasped-stack plans end (2026-11-27 diag): true-law rollout; A's final error split (xy / z / yaw / B moved),
A relative to B's top (xy offset, bottom height above B top), max height of A's bottom, steps held, wrist yaw used.
usage (repo root): stack_end.py <plans dir> <label> <task> <a:b>"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import numpy as np
import mechlib as M
sys.path.insert(0, HERE)
import diag_tasks  # noqa
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-28_fixes', 'scripts'))
try:
  import fix_tasks  # noqa: 2026-11-28 variants
except Exception as _e:
  print('fix_tasks not imported:', _e)
from simtools import sim_true
from classify import classify
T = M.T
pdir, lab, task, rng = sys.argv[1:5]; a_, b_ = map(int, rng.split(':'))
h = T.CUBE_H
for s in range(a_, b_):
  f = os.path.join(pdir, f'{lab}_{task}_{s}.npz')
  if not os.path.exists(f):
    continue
  t = T.TASKS[task](s); m = t.model; us = np.load(f)['us']; X = sim_true(t, us)
  a = T._qpos_adr(m, 'cubeA'); b = T._qpos_adr(m, 'cubeB'); g = np.asarray(t.x_goal); w = T._qpos_adr(m, 'wx')
  Qm = np.diag(np.asarray(t.metric_Q))
  e = X[-1] - g
  xy = Qm[a] * e[a] ** 2 + Qm[a + 1] * e[a + 1] ** 2; zz = Qm[a + 2] * e[a + 2] ** 2
  q, qg = X[-1, a + 3:a + 7], g[a + 3:a + 7]; yaw = np.mean(Qm[a + 3:a + 7]) * (1 - (q @ qg) ** 2)
  bpos = sum(Qm[b + i] * (X[-1, b + i] - g[b + i]) ** 2 for i in range(3))
  relAB = X[:, a:a + 2] - X[:, b:b + 2]; dxyB = 1e3 * np.linalg.norm(relAB, axis=1)
  bottom_above_Btop = 1e3 * ((X[:, a + 2] - h) - (X[:, b + 2] + h))
  yawA = np.degrees(np.unwrap(2 * np.arctan2(X[:, a + 6], X[:, a + 3]))); yg = np.degrees(2 * np.arctan2(qg[3], qg[0]))
  r = classify(t, us)
  print(f"{lab} s{s}: {r['cls']:16s} metric {r['mT']:.3f} (xy {xy:.3f} z {zz:.3f} yaw {yaw:.3f} B {bpos:.3f}) | A-B xy end {dxyB[-1]:5.1f} mm, "
        f"A bottom vs B top end {bottom_above_Btop[-1]:+6.1f} mm, max {bottom_above_Btop.max():+6.1f} mm | A yaw change {yawA[-1]-yawA[0]:+5.0f} (need {((yg - yawA[0] + 180) % 360) - 180:+5.0f}) "
        f"| wrist yaw range {np.degrees(np.ptp(X[:, w + 5])):4.0f} | held {r['n_held']} held+air {r['n_held_air']}", flush=True)
