"""Carry plans under the TRUE task (GripperCapsuleCarry): z-heavy discovery plans (CCZ10/CCZ30/CCZ10XYT) vs the C-0 finals."""
import os, sys
MECH = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech'
sys.path.insert(0, os.path.join(MECH, 'scripts'))
import numpy as np, mujoco
import mechlib as M
from simtools import sim_true
R = os.path.join(MECH, 'results')
src = {'CCZ10': ('dg/plans', 'GripperCapsuleCarryZ10'), 'CCZ30': ('dg/plans', 'GripperCapsuleCarryZ30'),
       'CCZ10XYT': ('dg/plans', 'GripperCapsuleCarryZ10XYT'), 'C0Z10': ('se/plans', 'GripperCapsuleCarry'),
       'C0Z30': ('se/plans', 'GripperCapsuleCarry')}
labs = sys.argv[1].split(',') if len(sys.argv) > 1 else list(src)
seeds = range(10)
show = int(sys.argv[2]) if len(sys.argv) > 2 else -1
for lab in labs:
  print(f'== {lab}')
  for s in seeds:
    d_, task = src[lab]; pf = os.path.join(R, d_, f'{lab}_{task}_{s}.npz')
    if not os.path.exists(pf): continue
    t = M.T.TASKS['GripperCapsuleCarry'](s); m = t.model; dd = mujoco.MjData(m)
    us = np.load(pf)['us']; X = sim_true(t, us)
    a = M.T._qpos_adr(m, 'cubeA'); w = M.T._qpos_adr(m, 'wx'); g = np.asarray(t.x_goal); Q = np.asarray(t.Q); Qm = np.asarray(t.metric_Q)
    pa = X[:, a:a+3]; z0 = pa[0, 2]
    e = X[-1] - g; xy = Qm[a, a]*e[a]**2 + Qm[a+1, a+1]*e[a+1]**2; zz = Qm[a+2, a+2]*e[a+2]**2
    va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id]); vel = sum(Qm[va+k, va+k]*e[va+k]**2 for k in range(6))
    # trajectory stage cost on A position only (true Q), and terminal
    Jst = sum(Q[a+i, a+i]*((X[k, a+i]-g[a+i])**2) for k in range(1, X.shape[0]) for i in range(3))
    lift = pa[:, 2] - z0; up = np.where(lift > 0.005)[0]; k_up = up[0] if len(up) else -1
    # grasp at each step: both pad sides within 3 mm of capsule
    ga = m.geom('capA').id; L = [m.geom(n).id for n in ('pad0', 'pad1')]; Rr = [m.geom(n).id for n in ('padr0', 'padr1')]
    ft = np.zeros(6)
    def held(k):
      dd.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, dd)
      gl = min(mujoco.mj_geomDistance(m, dd, i, ga, 0.2, ft) for i in L); gr = min(mujoco.mj_geomDistance(m, dd, i, ga, 0.2, ft) for i in Rr)
      return gl < 0.003 and gr < 0.003
    H = np.array([held(k) for k in range(X.shape[0])])
    lifted = lift > 0.02
    xy_lifted = np.sum(np.linalg.norm(np.diff(pa[:, :2], axis=0), axis=1)[lifted[1:]]) * 1e3
    xy_table = np.sum(np.linalg.norm(np.diff(pa[:, :2], axis=0), axis=1)[~lifted[1:]]) * 1e3
    dgoal = np.linalg.norm(g[a:a+2] - pa[0, :2]) * 1e3
    wxy_end = 1e3 * np.linalg.norm(X[-1, w:w+2] - X[0, w:w+2] - (g[a:a+2] - pa[0, :2]))
    print(f' s{s} metric {xy+zz+vel:.3f} (xy {xy:.3f} z {zz:.3f} vel {vel:.3f}) | A pos stage cost {Jst:6.1f} | lift max {1e3*lift.max():4.0f} mm at k {int(np.argmax(lift))}, off table k {k_up} | '
          f'held {H.sum():2d}/{len(H)} steps (end {"Y" if H[-1] else "n"}) | A xy moved lifted {xy_lifted:4.0f} / on table {xy_table:4.0f} of {dgoal:.0f} mm | wrist xy end vs needed {wxy_end:4.0f} mm')
    if s == show:
      for k in range(0, X.shape[0], 6):
        print(f'    k {k:2d} A xy-to-goal {1e3*np.linalg.norm(pa[k,:2]-g[a:a+2]):5.0f} A z {1e3*lift[k]:5.0f} | wrist dxy {1e3*np.linalg.norm(X[k,w:w+2]-X[0,w:w+2]):5.0f} wz {1e3*X[k,w+2]:5.0f} jaws {1e3*X[k,M.T._qpos_adr(m,"jl")]:4.0f} {1e3*X[k,M.T._qpos_adr(m,"jr")]:4.0f} held {"Y" if H[k] else "."}')
