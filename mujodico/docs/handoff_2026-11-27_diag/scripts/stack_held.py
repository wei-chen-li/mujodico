import os, sys
MECH = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech'
sys.path.insert(0, os.path.join(MECH, 'scripts'))
import numpy as np, mujoco
import mechlib as M
from simtools import sim_true
for lab, task, s in [('KPJMR', 'GripperCubeStackM03', 1), ('KZ10', 'GripperCubeStack', 17), ('CCZ10XYT', 'GripperCapsuleCarryZ10XYT', 9), ('CCZ10XYT', 'GripperCapsuleCarryZ10XYT', 0)]:
  d_ = 'nx/plans' if lab.startswith('K') else 'dg/plans'
  pf = os.path.join(MECH, 'results', d_, f'{lab}_{task}_{s}.npz')
  if not os.path.exists(pf):
    import glob; print('missing', pf, glob.glob(os.path.join(MECH, 'results', d_, f'{lab}_*_{s}.npz'))); continue
  base = 'GripperCubeStack' if lab.startswith('K') else 'GripperCapsuleCarry'
  t = M.T.TASKS[base](s); m = t.model; dd = mujoco.MjData(m)
  X = sim_true(t, np.load(pf)['us']); a = M.T._qpos_adr(m, 'cubeA'); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id])
  ga = m.geom('capA' if 'Capsule' in base else 'cubeA').id; ft = np.zeros(6)
  L = [m.geom(n).id for n in ('pad0', 'pad1')]; R = [m.geom(n).id for n in ('padr0', 'padr1')]
  z0 = X[0, a+2]; rows = []
  for k in range(X.shape[0]):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, dd)
    gl = min(mujoco.mj_geomDistance(m, dd, i, ga, 0.2, ft) for i in L); gr = min(mujoco.mj_geomDistance(m, dd, i, ga, 0.2, ft) for i in R)
    rows.append((gl < 0.003 and gr < 0.003, 1e3*(X[k, a+2]-z0), np.linalg.norm(X[k, va:va+3])))
  H = np.array([r[0] for r in rows]); z = np.array([r[1] for r in rows]); v = np.array([r[2] for r in rows])
  air = z > 5
  print(f'{lab} s{s} ({base}): held {H.sum()}/{len(H)} steps; airborne (>5 mm) {air.sum()} steps, of which held {np.sum(H & air)}; '
        f'max lift {z.max():.0f} mm at k {z.argmax()}; end speed {v[-1]:.2f} m/s; held steps: {np.where(H)[0].tolist()}')
