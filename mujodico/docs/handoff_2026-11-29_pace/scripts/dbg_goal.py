import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/check_pace_tasks.py').read().split('def metric')[0])
for name in ['GripperCubeStackSymH', 'GripperCubeStackSymPlat15H']:
  t = T.TASKS[name](3); m = t.model; a = T._qpos_adr(m, 'cubeA'); b = T._qpos_adr(m, 'cubeB')
  x0 = np.array(t.x_0, float); x0[a:a + 7] = np.asarray(t.x_goal)[a:a + 7]
  print(name, 'goal A', np.round(np.asarray(t.x_goal)[a:a+7], 4), 'B', np.round(x0[b:b+3], 4), 'nq', m.nq, 'len x', len(x0))
  for z in (0.0, 0.002, 0.005):
    x1 = x0.copy(); x1[a + 2] += z
    X = np.asarray(sim_true(t, np.zeros((40, m.nu)), x0=x1)); bad = np.where(~np.isfinite(X).all(1))[0]
    print(f'  +{z*1e3:.0f} mm: first nan row {bad[:1]}, A end {np.round(X[-1, a:a+3]*1e3,1) if not len(bad) else None}, A k1 {np.round(X[1, a:a+3]*1e3,1)}')
  # A exactly at goal and use the task's own u_ref-style controls: what does sim_true expect?
import inspect, simtools; print(inspect.signature(simtools.sim_true))
