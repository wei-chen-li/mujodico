"""Proposal 4 probe (Allegro): is the missing grasp a JOINT (bilinear) move that no single direction descends?
At a stored plan (no-pinch misses), from step k0 on: d1 = move the thumb command a fraction a of the way to the thumb
configuration that minimises the thumb-bar gap (random search, as thumb_reach.py), d2 = raise the wrist-z target by b mm
(ramped over 15 steps from k0 + 10).  True-law task cost J (stage + terminal + control, the task's own Q / Qf / R) on the grid.
Reports J and bar lift, the axis-only and diagonal changes, and the interaction J(a,b) - J(a,0) - J(0,b) + J(0,0).
usage: probe_allegro.py <plans dir> <label> <task> <seeds> [k0_back=30]"""
import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from simtools import sim_true
from mujodico.examples.methods import util
T = M.T
d, lab, task, seeds = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(',')]
kb = int(sys.argv[5]) if len(sys.argv) > 5 else 30
A = (0.0, 0.25, 0.5, 0.75, 1.0); B = (0.0, 0.02, 0.04, 0.06, 0.08)
for s in seeds:
  t = T.TASKS[task](s); m = t.model; dd = mujoco.MjData(m); bar = m.geom('bar').id; ft = np.zeros(6)
  Q = np.asarray(t.Q); Qf = np.asarray(t.Qf); Rm = np.asarray(t.R); g = np.asarray(t.x_goal); qi = t.quaternion_w_idxs
  def cost(U, X):
    return (sum(float(util.state_cost(Q, g, x, qi)) for x in X[:-1]) + float(util.state_cost(Qf, g, X[-1], qi))
            + float(np.einsum('ti,ij,tj->', U - t.u_ref, Rm, U - t.u_ref)))
  thg = [gg for gg in range(m.ngeom) if m.body(int(m.geom_bodyid[gg])).name.startswith('th') and (m.geom_contype[gg] or m.geom_conaffinity[gg])]
  th = [int(m.joint(f'thj{i}').qposadr[0]) for i in range(4)]; thid = [m.joint(f'thj{i}').id for i in range(4)]
  tha = [i for i in range(m.nu) if int(m.actuator_trnid[i, 0]) in thid]
  lo = m.jnt_range[thid]; rng = np.random.default_rng(0)
  us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us']; X = sim_true(t, us); N = len(us); k0 = N - kb
  a_bar = m.joint('bar').qposadr[0]; z0 = X[0, a_bar + 2]
  gap = lambda: min(mujoco.mj_geomDistance(m, dd, gg, bar, 0.5, ft) for gg in thg)
  dd.qpos[:] = X[k0, :m.nq]; mujoco.mj_kinematics(m, dd); g0 = gap(); best, qb = 1e9, None
  for _ in range(3000):
    q = X[k0, :m.nq].copy(); q[th] = rng.uniform(lo[:, 0], lo[:, 1]); dd.qpos[:] = q; mujoco.mj_kinematics(m, dd)
    gv = gap()
    if gv < best:
      best, qb = gv, q[th].copy()
  dth = qb - (us[k0, tha] + t.u_offset[tha])   # command change that targets the gap-minimising thumb configuration
  J = np.zeros((len(A), len(B))); L = np.zeros_like(J)
  for i, a in enumerate(A):
    for j, b in enumerate(B):
      U = us.copy(); U[k0:, tha] += a * dth
      ramp = np.clip((np.arange(N) - (k0 + 10)) / 15.0, 0, 1); U[:, 2] += b * ramp
      Y = sim_true(t, U); J[i, j] = cost(U, Y); L[i, j] = 1e3 * (Y[-1, a_bar + 2] - z0)
  I = J - J[:, :1] - J[:1, :] + J[0, 0]
  print(f'== {lab} {task} s{s} k0 {k0}: thumb gap {1e3*g0:.1f} mm -> reachable {1e3*best:.1f} mm; J0 {J[0,0]:.2f}')
  print('   J(a rows, b cols mm 0/20/40/60/80):\n' + '\n'.join('    a %.2f: ' % a + ' '.join(f'{v:8.2f}' for v in J[i]) for i, a in enumerate(A)))
  print('   bar z @T (mm):\n' + '\n'.join('    a %.2f: ' % a + ' '.join(f'{v:6.1f}' for v in L[i]) for i, a in enumerate(A)))
  print(f'   axis-only best dJ: thumb {J[1:,0].min()-J[0,0]:+.2f}  wrist {J[0,1:].min()-J[0,0]:+.2f}  | joint best dJ {J[1:,1:].min()-J[0,0]:+.2f}'
        f'  min interaction {I[1:,1:].min():+.2f}', flush=True)
