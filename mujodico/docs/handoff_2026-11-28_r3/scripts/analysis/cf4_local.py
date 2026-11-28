"""Local test: from the TRUE state at kp, apply (a) slow lift (g=1), (b) hold pre-lift command, under each smoothing level.
Also reports how far the planned (iterate) behaviour is: z of the bar and finger-object normal force sum."""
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
roll = lambda x0, U, eps: np.asarray(tm.rollout(np.asarray(x0, np.float64), np.asarray(U, np.float64), eps)[0])
us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us']; X = roll(t.x_0, us, 0.0)
a = m.joint(obj).qposadr[0]; w = m.joint('wx').qposadr[0]; z0 = X[0, a + 2]
base = us[kp - 1].copy(); base[:3] = X[kp, w:w + 3] - off[:3]
L = 25; U = []
for i in range(1, L + 1):
  u = base.copy(); u[2] += 0.10 * i / L; U.append(u)
U = np.array(U + [U[-1]] * 20); H = np.repeat(us[kp - 1:kp], 45, 0)
eref = t.contact_smoothing
for sig in (0.0, 0.001, 0.01, 0.1, 1.0):
  Y = roll(X[kp], U, sig * eref); Z = roll(X[kp], H, sig * eref)
  zy = 1e3 * (Y[:, a + 2] - z0); zh = 1e3 * (Z[:, a + 2] - z0); wy = 1e3 * (Y[:, w + 2] - X[kp, w + 2])
  print(f'sigma {sig:6.3f}: from true pinch, slow lift: wrist +{wy[L]:5.1f}  bar z {zy[5]:6.1f} {zy[10]:6.1f} {zy[L]:6.1f} hold {zy[-1]:6.1f} | hold cmd: bar z {zh[10]:6.1f} {zh[-1]:6.1f}', flush=True)
