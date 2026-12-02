"""How far can the wrist force A into the block face?  Pads placed behind A (+x side) at A's height, wrist target swept toward -x."""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
for task in sys.argv[1].split(','):
  t = T.TASKS[task](0); m = t.model; a = T._qpos_adr(m, 'cubeA'); dd = mujoco.MjData(m); ft = np.zeros(6)
  ga, gb = m.geom('cubeA').id, m.geom('cubeB').id; ax, ay = t.x_0[a], t.x_0[a + 1]
  for depth in (0.0, 0.02, 0.05, 0.10):
    N = 60; u = np.zeros((N, m.nu)); k = np.arange(N)
    # wrist: go to x = ax + 0.06 (behind A), y = ay, z = 0.03+0.051 (pads at A's mid height), then push to x = -depth
    u[:, 0] = np.where(k < 20, ax + 0.06, np.maximum(ax + 0.06 - (k - 20) * 0.01, -depth)); u[:, 1] = ay
    u[:, 2] = np.where(k < 10, 0.0, 0.03 + 0.051 - 0.15); u[:, 6:8] = -0.04   # jaws closed: the pads act as one pusher behind A
    X = np.asarray(sim_true(t, u)); pen = []
    for j in range(N + 1):
      dd.qpos[:] = X[j, :m.nq]; mujoco.mj_kinematics(m, dd); pen.append(mujoco.mj_geomDistance(m, dd, ga, gb, 0.3, ft))
    print(f'{task:22s} wrist target x={-depth*1e3:5.0f} mm: A x end {1e3*X[-1,a]:6.1f} mm (face at 0, A half 25) | A-block min dist {1e3*min(pen):6.1f} mm', flush=True)
