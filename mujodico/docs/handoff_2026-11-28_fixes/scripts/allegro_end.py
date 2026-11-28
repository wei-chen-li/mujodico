"""How Allegro bar plans reach the goal (2026-11-28 step 1): per stored plan (true law), last 12 steps: bar z (mm above
start), bar speed, tip-bar gaps (thumb / nearest finger / 2nd finger, mm), wrist linear speed.  usage: allegro_end.py <plans> <label> <seeds>"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-27_diag', 'scripts'))
import diag_tasks  # noqa
sys.path.insert(0, HERE)
import fix_tasks  # noqa
from simtools import sim_true
T = M.T
d, lab, seeds = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(',')]
for s in seeds:
  t = T.TASKS['AllegroBarLift'](s); m = t.model; dd = mujoco.MjData(m); ft = np.zeros(6); bar = m.geom('bar').id
  us = np.load(os.path.join(d, f'{lab}_AllegroBarLift_{s}.npz'))['us']; X = sim_true(t, us)
  tips = {n: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == n and (m.geom_contype[g] or m.geom_conaffinity[g])] for n in ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')}
  a = m.joint('bar').qposadr[0]; va = m.nq + int(m.jnt_dofadr[m.joint('bar').id]); w = m.joint('wx').qposadr[0]; vw = m.nq + int(m.jnt_dofadr[m.joint('wx').id])
  print(f'== {lab} s{s}')
  for k in range(X.shape[0] - 12, X.shape[0]):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
    G = {n: 1e3 * min(mujoco.mj_geomDistance(m, dd, g, bar, 0.5, ft) for g in gs) for n, gs in tips.items()}
    fg = sorted([G['ff_tip'], G['mf_tip'], G['rf_tip']])
    print(f"  k {k:2d} bar z {1e3*(X[k,a+2]-X[0,a+2]):6.1f} mm v {np.linalg.norm(X[k,va:va+3]):.2f} | thumb {G['th_tip']:5.1f} fingers {fg[0]:5.1f} {fg[1]:5.1f} | wrist v {np.linalg.norm(X[k,vw:vw+3]):.2f} m/s")
