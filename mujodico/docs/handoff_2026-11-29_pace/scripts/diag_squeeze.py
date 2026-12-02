"""Squeeze-then-lift probe (2026-11-30 pm): from the first gripped step, close both jaw targets by dq (10-step ramp), then raise the wrist
target by Dz (10-step ramp starting 10 steps later); same plan otherwise.  If squeeze + lift carries the cube over, the plan's grasp was
too weak to lift (planner never commits to a firm pinch).  usage: diag_squeeze.py <plans dir> <label> <Task> <seeds,comma>"""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import simtools
D, lab, task, seeds = sys.argv[1:5]
for s in map(int, seeds.split(',')):
  t = T.TASKS[task](s); m = t.model; us = np.load(os.path.join(D, f'{lab}_{task}_{s}.npz'))['us']; N = us.shape[0]
  Qm, g = np.asarray(t.metric_Q), np.asarray(t.x_goal); met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
  a = T._qpos_adr(m, 'cubeA'); gB = m.geom('cubeB').id; bt = t.x_0[T._qpos_adr(m, 'cubeB') + 2] + m.geom_size[gB][2]
  Ag = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name == 'cubeA']
  L = [m.geom(n).id for n in ('pad0', 'pad1')]; R = [m.geom(n).id for n in ('padr0', 'padr1')]
  dd = mujoco.MjData(m); ft = np.zeros(6)
  def held(x):
    dd.qpos[:] = x[:m.nq]; mujoco.mj_kinematics(m, dd)
    return min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in L for j in Ag) < 0.003 and \
           min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in R for j in Ag) < 0.003
  X = np.asarray(simtools.sim_true(t, us)); H = np.array([held(x) for x in X])
  if not H.any(): print(f'{lab} s{s}: never gripped'); continue
  k0 = int(np.argmax(H)); out = []
  for dq in (0.0, 0.005, 0.01):
    for Dz in (0.02, 0.05):
      u2 = us.copy(); r1 = np.clip((np.arange(N) - k0) / 10.0, 0, 1); r2 = np.clip((np.arange(N) - k0 - 10) / 10.0, 0, 1)
      u2[:, 6] -= dq * r1; u2[:, 7] -= dq * r1; u2[:, 2] += Dz * r2
      X2 = np.asarray(simtools.sim_true(t, u2))
      out.append(f'sq{int(dq*1e3)} +{int(Dz*1e3)}: Abot {1e3*(X2[:, a+2].max()-0.025-bt):+.0f} end {1e3*(X2[-1, a+2]-0.025-bt):+.0f}')
  print(f'{lab} s{s} (k0 {k0}, base Abot max {1e3*(X[:, a+2].max()-0.025-bt):+.0f} mm): ' + ' | '.join(out), flush=True)
