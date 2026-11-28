"""From the planned pinch at step kp: raise the wrist target slowly from the ACTUAL wrist height (+100 mm over L steps), fingers held at
the plan's command amplified by g (squeeze = g x servo error at kp), hold 20 steps.  Reports bar z (mm above start) during/after."""
import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from simtools import sim_true
T = M.T
d, lab, s, kps = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(v) for v in sys.argv[4].split(',')]
task = sys.argv[5] if len(sys.argv) > 5 else 'AllegroBarLift'
t = T.TASKS[task](s); m = t.model; off = t.u_offset
us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us']; X = sim_true(t, us)
a = m.joint('bar').qposadr[0]; w = m.joint('wx').qposadr[0]; f = m.joint('ffj0').qposadr[0]; z0 = X[0, a + 2]
for kp in kps:
  qf = X[kp, f:f + 16]; uf = us[kp - 1, 6:] + off[6:]
  for g in (1, 2, 4, 8):
    for L in (10, 25):
      U = list(us[:kp])
      base = us[kp - 1].copy(); base[:3] = X[kp, w:w + 3] - off[:3]
      base[6:] = qf + g * (uf - qf) - off[6:]
      base = np.clip(base, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
      for i in range(1, L + 1):
        u = base.copy(); u[2] += 0.10 * i / L; U.append(u)
      U += [U[-1]] * 20
      Y = sim_true(t, np.array(U)); zy = 1e3 * (Y[:, a + 2] - z0); wz = 1e3 * (Y[:, w + 2] - X[kp, w + 2])
      print(f'kp {kp} g {g} L {L:2d}: wrist rise {wz[kp+L]:5.1f}  bar z at end of ramp {zy[kp+L]:6.1f}  after 20-step hold {zy[-1]:6.1f}  (min last 10 {zy[-10:].min():6.1f})', flush=True)
