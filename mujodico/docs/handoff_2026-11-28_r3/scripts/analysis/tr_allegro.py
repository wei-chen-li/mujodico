import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from simtools import sim_true
T = M.T
d, lab, task, seeds = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(',')]
step = int(sys.argv[5]) if len(sys.argv) > 5 else 3
for s in seeds:
  t = T.TASKS[task](s); m = t.model; dd = mujoco.MjData(m); ft = np.zeros(6); bar = m.geom('bar').id
  us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us']; X = sim_true(t, us)
  tips = {n: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == n and (m.geom_contype[g] or m.geom_conaffinity[g])] for n in ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')}
  a = m.joint('bar').qposadr[0]; w = m.joint('wx').qposadr[0]; off = t.u_offset
  print(f'== {lab} s{s} T={len(us)} bar0 {X[0,a:a+3].round(3)} wrist0 {X[0,w:w+3].round(3)}')
  for k in list(range(0, X.shape[0], step)) + [X.shape[0]-1]:
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
    G = {n: 1e3 * min(mujoco.mj_geomDistance(m, dd, g, bar, 0.5, ft) for g in gs) for n, gs in tips.items()}
    uk = us[min(k, len(us)-1)] + off
    print(f"  k {k:2d} bar xyz {1e3*X[k,a:a+3].round(4)} | wrist q {1e3*X[k,w:w+3].round(4)} cmd z {1e3*uk[2]:5.0f} | gaps th {G['th_tip']:5.1f} ff {G['ff_tip']:5.1f} mf {G['mf_tip']:5.1f} rf {G['rf_tip']:5.1f}")
