"""Decompose the final metric of near-solves: A position error (xy, z), yaw error, held over last 5.  usage: near_decomp.py <dir> <label> <Task> <seeds>"""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
D, lab, task, seeds = sys.argv[1:5]
for s in map(int, seeds.split(',')):
  f = os.path.join(D, f'{lab}_{task}_{s}.npz')
  if not os.path.exists(f): continue
  t = T.TASKS[task](s); m = t.model; X = np.asarray(sim_true(t, np.load(f)['us'])); a = T._qpos_adr(m, 'cubeA')
  Qm, g = np.asarray(t.metric_Q), np.asarray(t.x_goal); met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
  x = X[-1]; e = x[a:a + 3] - g[a:a + 3]
  yaw = lambda q: np.degrees(2 * np.arctan2(q[3], q[0])); dy = (yaw(x[a + 3:a + 7]) - yaw(g[a + 3:a + 7]) + 180) % 360 - 180
  dy90 = (dy + 45) % 90 - 45
  xq = x.copy(); xq[a + 3:a + 7] = g[a + 3:a + 7]
  print(f'{lab} s{s:2d}: metric {met(x):.4f} | A err xy {1e3*np.linalg.norm(e[:2]):4.0f} mm z {1e3*e[2]:5.1f} mm | yaw err {dy:6.1f} deg (mod 90: {dy90:5.1f}) | '
        f'metric with yaw fixed {met(xq):.4f}')
