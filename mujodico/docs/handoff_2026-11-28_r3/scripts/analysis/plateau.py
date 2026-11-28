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
d, lab, task, s, k0, kc = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
obj = sys.argv[7] if len(sys.argv) > 7 else 'bar'
t = T.TASKS[task](s); m = t.model; off = t.u_offset
Q = np.asarray(t.Q); Qf = np.asarray(t.Qf); Rm = np.asarray(t.R); g = np.asarray(t.x_goal); qi = t.quaternion_w_idxs
def cost(U, X):
  st = sum(float(util.state_cost(Q, g, x, qi)) for x in X[:-1]); te = float(util.state_cost(Qf, g, X[-1], qi))
  return st, te, float(np.einsum('ti,ij,tj->', U - t.u_ref, Rm, U - t.u_ref))
us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us'].copy()
us[kc:] = us[kc - 1]       # remove the end-game (hold the pre-yank command)
a = m.joint(obj).qposadr[0]; w = m.joint('wx').qposadr[0]
X = sim_true(t, us); z0 = X[0, a + 2]
print(f'{lab} s{s}: cmd-actual wrist z at k0 {1e3*(us[k0,2]+off[2]-X[k0+1,w+2]):.0f} mm')
for dl in (0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.1, 0.12, 0.15):
  U = us.copy(); U[k0:, 2] += dl; Y = sim_true(t, U); st, te, rc = cost(U, Y)
  print(f'  delta {1e3*dl:4.0f} mm: J = stage {st:7.2f} + term {te:7.2f} + ctrl {rc:6.3f} = {st+te+rc:7.2f} | bar z @k0+10 {1e3*(Y[k0+10,a+2]-z0):5.1f} @T {1e3*(Y[-1,a+2]-z0):5.1f}', flush=True)
