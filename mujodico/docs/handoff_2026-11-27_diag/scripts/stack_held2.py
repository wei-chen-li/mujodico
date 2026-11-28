import os, sys
MECH = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech'
sys.path.insert(0, os.path.join(MECH, 'scripts'))
import numpy as np, mujoco
import mechlib as M
from simtools import sim_true
for lab, s in [('KZ10', 17), ('KPJMR', 1)]:
  t = M.T.TASKS['GripperCubeStack'](s); m = t.model; dd = mujoco.MjData(m)
  X = sim_true(t, np.load(os.path.join(MECH, 'results/nx/plans', f'{lab}_GripperCubeStack_{s}.npz'))['us'])
  a = M.T._qpos_adr(m, 'cubeA'); b = M.T._qpos_adr(m, 'cubeB'); ga = m.geom('cubeA').id; gb = m.geom('cubeB').id; ft = np.zeros(6)
  P = {n: m.geom(n).id for n in ('pad0', 'pad1', 'padr0', 'padr1')}
  corners = [g for g in range(m.ngeom) if m.geom(g).name.startswith('cubeA_c')]
  z0 = X[0, a+2]; print(f'== {lab} s{s}')
  for k in range(0, X.shape[0], 5):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, dd)
    gp = {n: 1e3*mujoco.mj_geomDistance(m, dd, g, ga, 0.2, ft) for n, g in P.items()}
    cB = 1e3*min(mujoco.mj_geomDistance(m, dd, g, gb, 0.2, ft) for g in corners)
    R = dd.xmat[m.body('cubeA').id].reshape(3, 3); tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    print(f'  k {k:2d} A dz {1e3*(X[k,a+2]-z0):5.1f} tilt {tilt:4.0f} deg | A-B xy {1e3*np.linalg.norm(X[k,a:a+2]-X[k,b:b+2]):4.0f} mm, A corner-B gap {cB:6.1f} | pads ' + ' '.join(f'{v:6.1f}' for v in gp.values()))
