import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
f, task, s = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = T.TASKS[task](s); m = t.model; X = np.asarray(sim_true(t, np.load(f)['us'])); dd = mujoco.MjData(m); ft = np.zeros(6)
ga, gb = m.geom('cubeA').id, m.geom('cubeB').id; a = T._qpos_adr(m, 'cubeA'); w = T._qpos_adr(m, 'wx')
sph = [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith('cubeA_') and m.geom_type[i] == 2]
pen = []
for k in range(X.shape[0]):
  dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd); pen.append(mujoco.mj_geomDistance(m, dd, ga, gb, 0.3, ft))
k = int(np.argmin(pen)); dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
print(f'worst k {k}: A-box/block {1e3*pen[k]:.1f} mm | A pos {np.round(1e3*X[k,a:a+3],0)} | wrist {np.round(1e3*X[k,w:w+3],0)}')
for i in sph:
  d = mujoco.mj_geomDistance(m, dd, i, gb, 0.3, ft); n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
  print(f'   {n:16s} r {1e3*m.geom_size[i][0]:4.1f}  dist to block {1e3*d:6.1f} mm  pos {np.round(1e3*dd.geom_xpos[i],0)}')
print('first k with A-box/block < -10 mm:', next((j for j, p in enumerate(pen) if p < -0.01), None), '| pen series every 5:', [round(1e3*p) for p in pen[::5]])
