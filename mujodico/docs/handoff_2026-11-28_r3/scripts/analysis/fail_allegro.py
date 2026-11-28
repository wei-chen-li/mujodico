import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from simtools import sim_true
import tasks_tools_a as TA
T = M.T
d, lab, task, seeds = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(',')]
for s in seeds:
  t = T.TASKS[task](s); m = t.model; off = t.u_offset; dd = mujoco.MjData(m); ft = np.zeros(6); bar = m.geom('bar').id
  tips = {n: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == n and (m.geom_contype[g] or m.geom_conaffinity[g])] for n in ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')}
  us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us']; X = sim_true(t, us); N = len(us)
  a = m.joint('bar').qposadr[0]; w = m.joint('wx').qposadr[0]
  Rz = TA.rot_z(t.bar_yaw); wg = np.array([*t.bar_xy, 0.015]) + Rz @ TA.PINCH_OFF
  G = []
  for k in range(N + 1):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
    G.append([1e3 * min(mujoco.mj_geomDistance(m, dd, gg, bar, 0.5, ft) for gg in tips[n]) for n in ('th_tip', 'ff_tip', 'mf_tip', 'rf_tip')])
  G = np.array(G); fmin = G[:, 1:].min(1)
  kc = int(np.argmin(np.linalg.norm(X[:, w:w + 3] - wg, axis=1)))
  dw = 1e3 * Rz.T @ (X[kc, w:w + 3] - wg)
  print(f'{lab} s{s}: bar moved {1e3*np.linalg.norm(X[-1,a:a+2]-X[0,a:a+2]):4.0f} mm | min thumb gap {G[:,0].min():5.1f} (k {G[:,0].argmin()}) | '
        f'steps fingers<2mm {int((fmin<2).sum())} | closest wrist-to-witness-pinch k {kc}: d(bar frame) {dw.round(0)} mm, thumb {G[kc,0]:.0f} fingers {fmin[kc]:.0f} | end: thumb {G[-1,0]:.0f} fingers {fmin[-1]:.0f}', flush=True)
