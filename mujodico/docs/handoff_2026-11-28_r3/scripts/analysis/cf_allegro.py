"""Counterfactual hold test on Allegro transient solves (true law).  usage: cf_allegro.py <plans dir> <label> <seeds>"""
import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from simtools import sim_true
T = M.T
d, lab, seeds = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(',')]
for s in seeds:
  t = T.TASKS['AllegroBarLift'](s); m = t.model
  us = np.load(os.path.join(d, f'{lab}_AllegroBarLift_{s}.npz'))['us']; X = sim_true(t, us)
  a = m.joint('bar').qposadr[0]; z0 = X[0, a + 2]
  zz = 1e3 * (X[:, a + 2] - z0)
  k1 = int(np.argmax(zz > 2.0)); k0 = max(1, k1 - 2)
  def run(name, U):
    Y = sim_true(t, U)
    zy = 1e3 * (Y[:, a + 2] - z0)
    print(f'  {name:28s} z@T_plan {zy[len(us)]:6.1f}  z end {zy[-1]:6.1f}  min z last 20 {zy[-20:].min():6.1f}  max {zy[-20:].max():6.1f}  bar v end {np.linalg.norm(Y[-1, m.nq + m.jnt_dofadr[m.joint("bar").id]:][:3]):.3f}')
  print(f'== {lab} s{s}: lift starts k {k1} of {len(us)}; z@T {zz[-1]:.1f} mm; uz path {us[k0-1,2]:.3f} -> {us[-1,2]:.3f}')
  H = 30
  run('hold last cmd 30', np.concatenate([us, np.repeat(us[-1:], H, 0)]))
  for L in (8, 15, 25):
    ramp = us[k0 - 1] + (us[-1] - us[k0 - 1]) * (np.arange(1, L + 1)[:, None] / L)
    run(f'slow lift L={L} then hold', np.concatenate([us[:k0], ramp, np.repeat(us[-1:], H, 0)]))
  # hold the pre-lift command (is the pinch alone stable at z=0?), then lift slowly
  run('pre-lift hold 15, lift L15', np.concatenate([us[:k0], np.repeat(us[k0-1:k0], 15, 0), us[k0 - 1] + (us[-1] - us[k0 - 1]) * (np.arange(1, 16)[:, None] / 15), np.repeat(us[-1:], H, 0)]))
