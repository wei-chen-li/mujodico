"""Where does the off-law force act in the relaxed (stage-A) fingers-hard plans of the rigid prototype?"""
import os, sys
os.environ['JAX_PLATFORMS'] = 'cpu'
import numpy as np, mujoco, jax
jax.config.update('jax_enable_x64', True)
from mujodico import mjx
from mujodico.examples.benchmark_ippas import make_task
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
import hard_tasks  # noqa
P = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/results/pricing_2026-11-21/plans/'
name = 'FingersSphere2dRandomizedHardLong'
for seed in (0, 1, 2):
  task = make_task(name, seed)
  m = task.model; d = mujoco.MjData(m)
  if seed == 0:
    mo = mjx.put_model(m, impl='jax', contact_approximation='conic')
    do = mjx.fwd_position(mo, mjx.make_data(mo, impl=mo.impl))
    pairs = np.asarray(do._impl.contact.geom)
    gn = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g))
    print('pairs', [(gn(a), gn(b)) for a, b in pairs])
    print('joints', [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), m.jnt_range[j].round(3).tolist(), bool(m.jnt_limited[j])) for j in range(m.njnt)])
    print('dt', m.opt.timestep, 'nq', m.nq, 'nu', m.nu, 'ctrlrange', m.actuator_ctrlrange.tolist())
  z = np.load(P + f'pw5D_{name}_{seed}.npz'); xs, ws = z['xs'], z['ws']
  nq, nu = m.nq, m.nu; N = ws.shape[0]; ncon = len(pairs)
  F = np.linalg.norm(ws[:, nu:].reshape(N, ncon, 3), axis=2)
  gap = np.zeros((N, ncon)); fromto = np.zeros(6)
  for k in range(N):
    d.qpos[:] = xs[k + 1, :nq]; mujoco.mj_kinematics(m, d)
    for i, (a, b) in enumerate(pairs):
      gap[k, i] = mujoco.mj_geomDistance(m, d, int(a), int(b), 10.0, fromto)
  q = xs[:, :nq]
  lim = [j for j in range(m.njnt) if m.jnt_limited[j]]
  qa = np.stack([q[:, m.jnt_qposadr[j]] for j in lim], 1)
  lo, hi = m.jnt_range[lim, 0], m.jnt_range[lim, 1]
  near = np.minimum(qa - lo, hi - qa) < np.deg2rad(3)
  tot = F.sum()
  print(f'\nseed {seed}: x_goal-x0 obj angle {np.rad2deg(task.x_goal[nq-1]-task.x_0[nq-1]):.0f} deg; plan end angle moved {np.rad2deg(q[-1,nq-1]-q[0,nq-1]):.0f} deg')
  for thr in (0.001, 0.005, 0.02):
    print(f'  force share at gap > {thr*1e3:.0f} mm: {F[gap > thr].sum()/tot:.2f}')
  print('  force share per pair:', (F.sum(0) / tot).round(2).tolist())
  print('  per-pair mean gap weighted by force [mm]:', ((F * np.maximum(gap, 0)).sum(0) / np.maximum(F.sum(0), 1e-9) * 1e3).round(1).tolist())
  print('  steps with any limited joint within 3 deg of its range:', int(near.any(1).sum()), 'of', N + 1, '| per joint:', near.sum(0).tolist())
  dq = np.diff(qa, axis=0); rev = [(np.diff(np.sign(dq[np.abs(dq[:, j]) > 1e-3, j])) != 0).sum() for j in range(qa.shape[1])]
  print('  joint ranges used [deg]:', np.rad2deg(qa.min(0)).round(0).tolist(), np.rad2deg(qa.max(0)).round(0).tolist(), '| direction reversals per joint:', [int(r) for r in rev])
  touch = gap < 0.001
  sw = [(np.diff(touch[:, i].astype(int)) != 0).sum() for i in range(ncon)]
  print('  make/break switches per pair (gap<1mm):', [int(s) for s in sw])
  # off-law force across a gap: is that pair's gap opening because the link is retreating / at a limit?
  far = gap > 0.005
  w = F * far
  print(f'  of the force across a >5 mm gap, share applied while some limited joint is within 3 deg of its range: {w[near[1:].any(1)].sum()/max(w.sum(),1e-9):.2f}')
  th = np.rad2deg(q[:, nq - 1] - q[0, nq - 1])
  print('  object angle every 25 steps [deg]:', th[::25].round(0).tolist())
  print('  far-gap force per 25-step block [share]:', (w.reshape(8, 25, ncon).sum((1, 2)) / tot).round(2).tolist())
