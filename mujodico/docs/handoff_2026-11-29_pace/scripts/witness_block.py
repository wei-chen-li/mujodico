"""Scripted grasp -> lift -> carry -> place -> release witness for the block tasks, rebuilt at dt, dt/2, dt/4 (same continuous
keyframes).  Reports the held metric (last K coarse-equivalent steps), max A-block penetration, peak cube speed.
usage: witness_block.py <Task> <seeds,comma> [wz_grasp wz_carry wz_place]"""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import pace_tasks
from simtools import keyframes
task, seeds = sys.argv[1], [int(v) for v in sys.argv[2].split(',')]
zg, zc, zp = (float(v) for v in (sys.argv[3:6] if len(sys.argv) >= 6 else (0.06, 0.145, 0.112)))
for n in (2, 4):
  if task + f'F{n}' not in T.TASKS: pace_tasks.fine(task, n)
def plan(t):
  m = t.model; a = T._qpos_adr(m, 'cubeA'); x0 = np.asarray(t.x_0); g = np.asarray(t.x_goal)
  q = x0[a + 3:a + 7]; ya = 2 * np.arctan2(q[3], q[0]); ax, ay = x0[a], x0[a + 1]; gx, gy = g[a], g[a + 1]
  kf = [(0.6, dict(a_wx=ax, a_wy=ay, a_wz=0.12, a_wrz=ya, a_grip=0.04)), (1.1, dict(a_wz=zg)), (1.4, dict(a_grip=0.0)),
        (1.8, dict(a_wz=zc)), (3.0, dict(a_wx=gx, a_wy=gy)), (3.4, dict(a_wz=zp)), (3.6, dict(a_grip=0.04)), (3.9, dict(a_wz=0.17))]
  return keyframes(t, kf)
for s in seeds:
  row = []
  for nm in (task, task + 'F2', task + 'F4'):
    t = T.TASKS[nm](s); m = t.model; X = np.asarray(sim_true(t, plan(t))); k = round(0.05 / float(m.opt.timestep))
    Qm, g = np.asarray(t.metric_Q), np.asarray(t.x_goal); met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
    held = max(met(x) for x in X[::k][-6:]); a = T._qpos_adr(m, 'cubeA'); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id])
    dd = mujoco.MjData(m); ft = np.zeros(6); pen = 0.0
    for x in X[::k]:
      dd.qpos[:] = x[:m.nq]; mujoco.mj_kinematics(m, dd); pen = min(pen, mujoco.mj_geomDistance(m, dd, m.geom('cubeA').id, m.geom('cubeB').id, 0.3, ft))
    row.append(f'dt {m.opt.timestep:.4f}: held {held:.4f} A end {np.round(1e3*X[-1,a:a+3],0)} pen {-1e3*pen:.1f} vmax {np.max(np.linalg.norm(X[:,va:va+3],axis=1)):.2f}')
  print(f's{s}: ' + ' | '.join(row), flush=True)
