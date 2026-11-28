"""Do stored push plans still push A when the table is sticky (friction mu, priority 1)?  True law (sigma 0) on the modified model."""
import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
T = M.T
d, lab, task, seeds = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(',')]
mus = [float(v) for v in sys.argv[5].split(',')]
def tilt(q):  # angle between body z and world z
  w, x, y, z = q; return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
for s in seeds:
  us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us']
  for mu in mus:
    t = T.TASKS[task](s); m = t.model
    if mu > 0:
      gi = m.geom('table').id; m.geom_friction[gi, 0] = mu; m.geom_priority[gi] = 1
    tm = IppasLiftedMultipleShooting(t)
    X = np.asarray(tm.rollout(np.asarray(t.x_0, np.float64), np.asarray(us, np.float64), 0.0)[0])
    a = m.joint('cubeA').qposadr[0]; b = m.joint('cubeB').qposadr[0]
    Qm = np.asarray(getattr(t, 'metric_Q', t.Q)); g = np.asarray(t.x_goal)
    met = float(util.state_cost(Qm, g, X[-1], t.quaternion_w_idxs))
    print(f'{lab} s{s} mu {mu:5.1f}: A xy moved {1e3*np.linalg.norm(X[-1,a:a+2]-X[0,a:a+2]):5.0f} mm (path {1e3*np.abs(np.diff(X[:,a:a+2],axis=0)).sum():5.0f}) '
          f'max tilt {max(tilt(x[a+3:a+7]) for x in X):5.1f} deg  A max z +{1e3*(X[:,a+2].max()-X[0,a+2]):4.0f} mm  B moved {1e3*np.linalg.norm(X[-1,b:b+2]-X[0,b:b+2]):4.0f}  metric {met:.3f}', flush=True)
