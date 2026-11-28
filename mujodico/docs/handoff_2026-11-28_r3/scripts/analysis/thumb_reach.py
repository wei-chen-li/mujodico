"""Allegro misses: at the plan's final true state (and at k_end - 20), the min thumb-bar gap over 3000 random thumb configurations
(wrist / fingers / bar as in the state), the actual thumb gap, and the thumb's command - actual (rad).  usage: thumb_reach.py <plans> <label> <seeds>"""
import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, mujoco
import mechlib as M
from simtools import sim_true
T = M.T
d, lab, seeds = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(',')]
for s in seeds:
  t = T.TASKS['AllegroBarLift'](s); m = t.model; dd = mujoco.MjData(m); bar = m.geom('bar').id; ft = np.zeros(6)
  thg = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('th') and (m.geom_contype[g] or m.geom_conaffinity[g])]
  th = [int(m.joint(f'thj{i}').qposadr[0]) for i in range(4)]; thid = [m.joint(f'thj{i}').id for i in range(4)]
  tha = [i for i in range(m.nu) if int(m.actuator_trnid[i, 0]) in thid]
  lo = m.jnt_range[thid]; rng = np.random.default_rng(0)
  us = np.load(os.path.join(d, f'{lab}_AllegroBarLift_{s}.npz'))['us']; X = sim_true(t, us); N = len(us)
  gap = lambda: min(mujoco.mj_geomDistance(m, dd, g, bar, 0.5, ft) for g in thg)
  out = []
  for k in (N - 20, N):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd); g0 = gap(); best = 1e9
    for _ in range(3000):
      q = X[k, :m.nq].copy(); q[th] = rng.uniform(lo[:, 0], lo[:, 1]); dd.qpos[:] = q; mujoco.mj_kinematics(m, dd); best = min(best, gap())
    sl = (us[min(k, N - 1), tha] + t.u_offset[tha]) - X[k, th]
    out.append(f'k {k}: thumb gap {1e3*g0:5.1f} reachable min {1e3*best:5.1f} mm, cmd-actual {np.round(sl, 2)}, thumb q {np.round(X[k, th], 2)} range lo {np.round(lo[:,0],2)} hi {np.round(lo[:,1],2)}')
  print(f'== {lab} s{s}\n  ' + '\n  '.join(out), flush=True)
