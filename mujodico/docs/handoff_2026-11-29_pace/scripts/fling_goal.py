"""Per plan (true law): (a) best metric over time vs final, wrist / jaw motion after the best step; (b) A peak speed and the
A-block / A-table penetration in the 3 steps before it.  usage: fling_goal.py <dir> <label,..> <Task>"""
import os, sys, glob
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
D, labs, task = sys.argv[1:4]
rows = []
for lab in labs.split(','):
  for f in sorted(glob.glob(os.path.join(D, f'{lab}_{task}_*.npz'))):
    s = int(f.rsplit('_', 1)[1][:-4]); t = T.TASKS[task](s); m = t.model; us = np.load(f)['us']; X = np.asarray(sim_true(t, us))
    Qm, g = np.asarray(t.metric_Q), np.asarray(t.x_goal); met = np.array([float(util.state_cost(Qm, g, x, t.quaternion_w_idxs)) for x in X])
    a = T._qpos_adr(m, 'cubeA'); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id]); w = T._qpos_adr(m, 'wx'); jl = T._qpos_adr(m, 'jl')
    pos_err = 1e3 * np.linalg.norm(X[:, a:a + 3] - g[a:a + 3], axis=1)
    kb = int(np.argmin(pos_err)); sp = np.linalg.norm(X[:, va:va + 3], axis=1); kf = int(np.argmax(sp))
    dd = mujoco.MjData(m); ft = np.zeros(6); ga, gb = m.geom('cubeA').id, m.geom('cubeB').id
    pen = []
    for k in range(max(0, kf - 3), kf + 1):
      dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd); pen.append(1e3 * mujoco.mj_geomDistance(m, dd, ga, gb, 0.3, ft))
    wrist_after = 1e3 * np.linalg.norm(X[-1, w:w + 3] - X[kb, w:w + 3]); jaw_after = 1e3 * (X[-1, jl] - X[kb, jl])
    rows.append((lab, s, pos_err[kb], kb, pos_err[-1], wrist_after, jaw_after, sp[kf], kf, min(pen)))
    print(f'{lab} s{s:2d}: A closest {pos_err[kb]:5.0f} mm at k {kb:2d} -> final {pos_err[-1]:5.0f} mm | wrist moved {wrist_after:4.0f} mm, '
          f'jaw opened {jaw_after:+4.0f} mm after | A peak speed {sp[kf]:4.2f} m/s at k {kf:2d}, min A-block dist in 3 steps before {min(pen):6.1f} mm', flush=True)
r = np.array([x[2:] for x in rows], float)
print(f'== {len(rows)} plans: closest < 20 mm in {int((r[:,0] < 20).sum())}, of which final > 2x closest + 10 mm: {int(((r[:,0] < 20) & (r[:,2] > 2*r[:,0] + 10)).sum())} | '
      f'peak speed > 0.5 m/s: {int((r[:,5] > 0.5).sum())}, of those after > 3 mm penetration: {int(((r[:,5] > 0.5) & (r[:,7] < -3)).sum())}')
