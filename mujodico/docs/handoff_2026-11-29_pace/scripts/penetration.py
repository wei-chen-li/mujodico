import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
D, lab, task, seeds = sys.argv[1:5]
for s in map(int, seeds.split(',')):
  f = os.path.join(D, f'{lab}_{task}_{s}.npz')
  if not os.path.exists(f): continue
  t = T.TASKS[task](s); m = t.model; X = np.asarray(sim_true(t, np.load(f)['us'])); dd = mujoco.MjData(m); ft = np.zeros(6)
  ga, gb = m.geom('cubeA').id, m.geom('cubeB').id; a = T._qpos_adr(m, 'cubeA')
  pen = []
  for k in range(X.shape[0]):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd); pen.append(mujoco.mj_geomDistance(m, dd, ga, gb, 0.3, ft))
  pen = 1e3 * np.array(pen); q = X[-1, a + 3:a + 7]; tilt = np.degrees(2 * np.arccos(min(1, np.sqrt(q[0]**2 + q[3]**2))))
  print(f'{lab} s{s:2d}: A-box vs block distance: final {pen[-1]:6.1f} mm, min {pen.min():6.1f} mm (negative = penetration) | A tilt at T {tilt:4.0f} deg | A z {1e3*X[-1,a+2]:.0f} mm')
