"""Contact-parameter test on the block task: variants of geom solref (A, block, table) / refsafe / wrist force cap.
Reports rest drift, straight-push penetration, and replays of the worst fling / tunnel plans (peak A speed, worst penetration)."""
import os, sys, copy
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
DIR = 'mujodico/docs/handoff_2026-11-29_pace/results/cpu/plans'
def variant(t, tc, dr, refsafe_off, fcap):
  m = t.model
  if tc is not None:
    for i in range(m.ngeom):
      n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ''
      if n.startswith('cubeA') or n in ('cubeB', 'table'):
        m.geom_solref[i] = (tc, dr)
  if refsafe_off: m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_REFSAFE)
  if fcap is not None: m.actuator_forcerange[0:3] = [(-fcap, fcap)] * 3
  return t
print('default geom solref', T.TASKS['GripperBlockD30G1H'](0).model.geom_solref[0], 'timestep', T.TASKS['GripperBlockD30G1H'](0).model.opt.timestep, flush=True)
cases = [('default', None, None, False, None), ('tc0.02 dr2 refsafe-off', 0.02, 2.0, True, None),
         ('tc0.02 dr2 refsafe-off + wrist 20N', 0.02, 2.0, True, 20.0), ('dr2 only (tc floor)', 0.1, 2.0, False, None)]
plans = [('DK1A', 17, 'GripperBlockD30G1H'), ('DK3A', 16, 'GripperBlockD30G3H'), ('DK1L', 14, 'GripperBlockD30G1H'), ('DK3A', 6, 'GripperBlockD30G3H')]
import simtools
for cname, tc, dr, rs, fc in cases:
  simtools._TRUE.clear()   # the true-law model cache keys on geom_pos/size only, not solref / forcerange
  class V(T.TASKS['GripperBlockD30G1H']): pass
  out = []
  for lab, s, task in plans:
    simtools._TRUE.clear(); t = variant(T.TASKS[task](s), tc, dr, rs, fc); m = t.model
    X = np.asarray(sim_true(t, np.load(os.path.join(DIR, f'{lab}_{task}_{s}.npz'))['us']))
    a = T._qpos_adr(m, 'cubeA'); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id]); dd = mujoco.MjData(m); ft = np.zeros(6)
    ga, gb = m.geom('cubeA').id, m.geom('cubeB').id; pen = []
    for k in range(X.shape[0]):
      dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd); pen.append(mujoco.mj_geomDistance(m, dd, ga, gb, 0.3, ft))
    ok = np.all(np.isfinite(X))
    out.append(f'{lab}s{s}: vmax {np.nanmax(np.linalg.norm(X[:, va:va+3], axis=1)):.2f} pen {1e3*np.nanmin(pen):5.1f}' + ('' if ok else ' NaN'))
  # rest + straight push (jaws closed, wrist target 100 mm inside the face)
  simtools._TRUE.clear(); t = variant(T.TASKS['GripperBlockD30G1H'](0), tc, dr, rs, fc); m = t.model; a = T._qpos_adr(m, 'cubeA')
  Xr = np.asarray(sim_true(t, np.zeros((30, m.nu)))); drift = 1e3 * np.abs(Xr[-1, a:a + 3] - Xr[0, a:a + 3]).max()
  N = 60; u = np.zeros((N, m.nu)); k = np.arange(N); ax, ay = t.x_0[a], t.x_0[a + 1]
  u[:, 0] = np.where(k < 20, ax + 0.06, np.maximum(ax + 0.06 - (k - 20) * 0.01, -0.1)); u[:, 1] = ay; u[:, 2] = np.where(k < 10, 0.0, 0.081 - 0.15); u[:, 6:8] = -0.04
  Xp = np.asarray(sim_true(t, u)); dd = mujoco.MjData(m); ft = np.zeros(6); pp = []
  for j in range(N + 1):
    dd.qpos[:] = Xp[j, :m.nq]; mujoco.mj_kinematics(m, dd); pp.append(mujoco.mj_geomDistance(m, dd, m.geom('cubeA').id, m.geom('cubeB').id, 0.3, ft))
  print(f'{cname:36s} | rest drift {drift:.2f} mm | push pen {1e3*min(pp):5.2f} mm | ' + ' | '.join(out), flush=True)
