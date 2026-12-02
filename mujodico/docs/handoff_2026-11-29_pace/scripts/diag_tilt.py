"""Does the gripped cube rotate about the pinch axis? (2026-11-30 pm)  Per stored plan (true law, CPU): max cube tilt from its start
orientation over the run and while gripped, and the tilt at the max-height step.  usage: diag_tilt.py <plans dir> <label> <Task> <seeds>"""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import simtools
D, lab, task, seeds = sys.argv[1:5]
def ang(q0, q):
  return np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(q0, q)) / (np.linalg.norm(q0) * np.linalg.norm(q))))))
for s in map(int, seeds.split(',')):
  t = T.TASKS[task](s); m = t.model; us = np.load(os.path.join(D, f'{lab}_{task}_{s}.npz'))['us']
  a = T._qpos_adr(m, 'cubeA'); X = np.asarray(simtools.sim_true(t, us)); q0 = X[0, a + 3:a + 7]
  A = np.array([ang(q0, x[a + 3:a + 7]) for x in X])
  Ag = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name == 'cubeA']
  L = [m.geom(n).id for n in ('pad0', 'pad1')]; R = [m.geom(n).id for n in ('padr0', 'padr1')]; dd = mujoco.MjData(m); ft = np.zeros(6)
  def held(x):
    dd.qpos[:] = x[:m.nq]; mujoco.mj_kinematics(m, dd)
    return min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in L for j in Ag) < 0.003 and \
           min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in R for j in Ag) < 0.003
  H = np.array([held(x) for x in X])
  print(f'{lab} s{s}: tilt max {A.max():5.1f} deg | gripped max {A[H].max() if H.any() else 0:5.1f} | end {A[-1]:5.1f} | max Az {1e3*X[:, a+2].max():.0f} mm', flush=True)
