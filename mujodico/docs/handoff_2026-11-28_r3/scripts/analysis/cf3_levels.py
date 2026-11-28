"""Roll the 'slow lift from the planned pinch' counterfactual (g=1) and the original plan under the SMOOTHED surrogate at each level."""
import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, jax
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from mujodico.examples.methods import IppasLiftedMultipleShooting
T = M.T
d, lab, s, kp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
task = sys.argv[5] if len(sys.argv) > 5 else 'AllegroBarLift'
obj = sys.argv[6] if len(sys.argv) > 6 else 'bar'
t = T.TASKS[task](s); m = t.model; off = t.u_offset
tm = IppasLiftedMultipleShooting(t)
roll = lambda U, eps: np.asarray(tm.rollout(np.asarray(t.x_0, np.float64), np.asarray(U, np.float64), eps)[0])
us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us']; X = roll(us, 0.0)
a = m.joint(obj).qposadr[0]; w = m.joint('wx').qposadr[0]; z0 = X[0, a + 2]
U = list(us[:kp]); base = us[kp - 1].copy(); base[:3] = X[kp, w:w + 3] - off[:3]
if task.startswith('Allegro'):
  f = m.joint('ffj0').qposadr[0]; base[6:] = us[kp - 1, 6:]
L = 25
for i in range(1, L + 1):
  u = base.copy(); u[2] += 0.10 * i / L; U.append(u)
U = np.array(U + [U[-1]] * 20)
eref = t.contact_smoothing
for sig in (0.0, 0.001, 0.01, 0.1, 1.0):
  Y = roll(U, sig * eref); Z = roll(us, sig * eref)
  zy = 1e3 * (Y[:, a + 2] - z0); zp = 1e3 * (Z[:, a + 2] - z0)
  print(f'sigma {sig:6.3f}: slow-lift cf: bar z end of ramp {zy[kp+L]:6.1f} after hold {zy[-1]:6.1f} | original plan: z@T {zp[-1]:6.1f}, z@kp {zp[kp]:5.1f}, max over plan {zp.max():6.1f}', flush=True)
