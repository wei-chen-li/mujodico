# replay the exploit plans (BK1L s0, s2; BM1L s0) on the full-corner model: does A still enter the block?  + corner count
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
D = 'mujodico/docs/handoff_2026-11-29_pace/results/cpu/plans'
for lab, old, new, s in (('BK1L', 'GripperBlock30G1H', 'GripperBlockC30G1H', 0), ('BK1L', 'GripperBlock30G1H', 'GripperBlockC30G1H', 2),
                         ('BM1L', 'GripperBlock15G1H', 'GripperBlockC15G1H', 0),
                         ('BK1L', 'GripperBlock30G1H', 'GripperBlockD30G1H', 0), ('BK1L', 'GripperBlock30G1H', 'GripperBlockD30G1H', 2),
                         ('BM1L', 'GripperBlock15G1H', 'GripperBlockD15G1H', 0)):
  us = np.load(os.path.join(D, f'{lab}_{old}_{s}.npz'))['us']
  for task in (old, new):
    t = T.TASKS[task](s); m = t.model; X = np.asarray(sim_true(t, us)); dd = mujoco.MjData(m); ft = np.zeros(6)
    ga, gb = m.geom('cubeA').id, m.geom('cubeB').id
    pen = []
    for k in range(X.shape[0]):
      dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd); pen.append(mujoco.mj_geomDistance(m, dd, ga, gb, 0.3, ft))
    nA = sum(1 for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith('cubeA_c'))
    print(f'{lab} s{s} on {task:20s}: A corner spheres {nA} | A-block min distance {1e3*min(pen):6.1f} mm | A z end {1e3*X[-1,T._qpos_adr(m,"cubeA")+2]:.0f}', flush=True)
