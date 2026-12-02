"""Grip-force check on shelf carries: from the first SETTLED hold (5 consecutive held steps) apply jaw squeeze -dj and/or wrist lift +dz
(10-step ramps), true law.  usage: grip_probe.py <plans dir> <label> <Task> <seeds,comma>"""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
D, lab, task, seeds = sys.argv[1:5]
t0 = T.TASKS[task](0); m = t0.model
for i in range(m.nu):
  print('act', i, m.actuator(i).name, 'kp', m.actuator_gainprm[i, 0], 'ctrl', m.actuator_ctrlrange[i].round(3), 'force', m.actuator_forcerange[i].round(2),
        'R', round(float(np.asarray(t0.R)[i, i]), 4), 'u_ref', round(float(np.asarray(t0.u_ref)[i]), 3))
A = m.body('cubeA').id; print('A mass', m.body_mass[A], '-> min squeeze per jaw (mu 1.2, 2 sides):', round(m.body_mass[A] * 9.81 / 2.4, 3), 'N')
for s in map(int, seeds.split(',')):
  t = T.TASKS[task](s); m = t.model; us = np.load(os.path.join(D, f'{lab}_{task}_{s}.npz'))['us']; N = us.shape[0]
  Qm, g = np.asarray(t.metric_Q), np.asarray(t.x_goal); met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
  a = T._qpos_adr(m, 'cubeA'); dd = mujoco.MjData(m); ft = np.zeros(6); b = T._qpos_adr(m, 'cubeB'); half = m.geom_size[m.geom('cubeB').id][0]
  L = [m.geom(n).id for n in ('pad0', 'pad1')]; R = [m.geom(n).id for n in ('padr0', 'padr1')]; ga = [m.geom('cubeA').id]
  def held(X):
    out = []
    for k in range(X.shape[0]):
      dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
      out.append(min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in L for j in ga) < 0.003 and
                 min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in R for j in ga) < 0.003)
    return np.array(out)
  X = np.asarray(sim_true(t, us)); Hd = held(X)
  run = np.convolve(Hd.astype(int), np.ones(5, int), 'valid'); ks = np.where(run == 5)[0]
  if not len(ks): print(f'{lab} s{s}: no settled hold'); continue
  k0 = int(ks[0]); print(f'== {lab} s{s}: settled hold from k {k0}; base T {met(X[-1]):.3f} held {max(met(x) for x in X[-6:]):.3f} maxAz {1e3*X[:,a+2].max():.0f}')
  pb = X[0, b:b + 2]
  for dj in (0.0, 0.01, 0.02, 0.025):
    row = []
    for dz in (0.0, 0.03, 0.05, 0.07):
      u2 = us.copy(); ramp = np.clip((np.arange(N) - k0) / 10.0, 0, 1)
      u2[:, 6:8] = np.minimum(u2[:, 6:8], np.maximum((us[:, 6:8] + 0) - dj * ramp[:, None], -np.inf))  # squeeze: lower jaw targets by dj
      u2[:, 6:8] = np.maximum(u2[:, 6:8] + np.asarray(getattr(t, 'u_offset', np.zeros(m.nu)))[6:8], m.actuator_ctrlrange[6:8, 0]) - np.asarray(getattr(t, 'u_offset', np.zeros(m.nu)))[6:8]
      u2[:, 2] += dz * ramp
      X2 = np.asarray(sim_true(t, u2)); H2 = held(X2)
      row.append(f'dz+{int(dz*1e3):2d}: held {max(met(x) for x in X2[-6:]):.3f} maxAz {1e3*X2[:,a+2].max():3.0f} hold {H2[k0:].mean():.2f}')
    print(f'  squeeze -{int(dj*1e3):2d}mm | ' + ' | '.join(row))
