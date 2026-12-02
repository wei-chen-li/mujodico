"""Frame-by-frame trace around the deepest A-block penetration: A-box/block distance, A z / speed, wrist z / servo force, pad
spheres' distance to the block and to A, which of A's collision spheres are inside the block.  usage: pen_trace.py <plan npz> <Task> <seed>"""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
f, task, s = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = T.TASKS[task](s); m = t.model; us = np.load(f)['us']; X = np.asarray(sim_true(t, us)); dd = mujoco.MjData(m); ft = np.zeros(6)
off = np.asarray(getattr(t, 'u_offset', np.zeros(m.nu)), float)
ga, gb = m.geom('cubeA').id, m.geom('cubeB').id; a = T._qpos_adr(m, 'cubeA'); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id])
w = T._qpos_adr(m, 'wx'); vw = m.nq + int(m.jnt_dofadr[m.joint('wx').id])
pads = ('pad0', 'pad1', 'padr0', 'padr1'); sph = [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith('cubeA_') and m.geom_type[i] == 2]
def dist(i, j): return 1e3 * mujoco.mj_geomDistance(m, dd, i, j, 0.3, ft)
pen = []
for k in range(X.shape[0]):
  dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd); pen.append(dist(ga, gb))
kw = int(np.argmin(pen)); print(f'{os.path.basename(f)}: worst A-block {pen[kw]:.1f} mm at k {kw}; block collides with pads: ' +
  ', '.join(p for p in pads if (m.geom_contype[m.geom(p).id] & m.geom_conaffinity[gb])))
print('   k | A-blk |  A z  A spd | wrist z  servo Fz (N) | pad->block (mm)          | pad->A (mm)              | A spheres inside block')
for k in range(max(0, kw - 6), min(X.shape[0], kw + 3)):
  dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
  kk = min(k, len(us) - 1); Fz = float(np.clip(600 * (us[kk, 2] + off[2] - X[k, w + 2]) - 60 * X[k, vw + 2], *m.actuator_forcerange[2]))
  inside = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i).replace('cubeA_', '') for i in sph if dist(i, gb) < -1]
  print(f'  {k:2d} | {pen[k]:5.1f} | {1e3*X[k,a+2]:4.0f} {np.linalg.norm(X[k,va:va+3]):5.2f} | {1e3*X[k,w+2]:5.0f} {Fz:7.1f}     | '
        + ' '.join(f'{dist(m.geom(p).id, gb):5.0f}' for p in pads) + ' | ' + ' '.join(f'{dist(m.geom(p).id, ga):5.0f}' for p in pads) + ' | ' + ','.join(inside))
