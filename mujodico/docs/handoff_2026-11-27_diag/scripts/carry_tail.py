import os, sys
MECH = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech'
sys.path.insert(0, os.path.join(MECH, 'scripts'))
import numpy as np, mujoco
import mechlib as M
from simtools import sim_true
for lab, task, s, k0 in [('CCZ10', 'GripperCapsuleCarryZ10', 0, 72), ('CCZ10', 'GripperCapsuleCarryZ10', 5, 76), ('CCZ30', 'GripperCapsuleCarryZ30', 3, 76)]:
  t = M.T.TASKS['GripperCapsuleCarry'](s); m = t.model; dd = mujoco.MjData(m)
  X = sim_true(t, np.load(os.path.join(MECH, 'results/dg/plans', f'{lab}_{task}_{s}.npz'))['us'])
  a = M.T._qpos_adr(m, 'cubeA'); w = M.T._qpos_adr(m, 'wx'); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id])
  ga = m.geom('capA').id; ft = np.zeros(6); z0 = X[0, a+2]
  P = {n: m.geom(n).id for n in ('pad0', 'pad1', 'padr0', 'padr1')}
  print(f'== {lab} s{s} (true law)')
  for k in range(k0, X.shape[0]):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, dd)
    gp = {n: mujoco.mj_geomDistance(m, dd, g, ga, 0.2, ft) for n, g in P.items()}
    # pad sphere heights relative to capsule centre
    hz = {n: dd.geom_xpos[g][2] - dd.xpos[m.body('cubeA').id][2] for n, g in P.items()}
    print(f'  k {k:2d} A dz {1e3*(X[k,a+2]-z0):5.1f} mm vz {X[k,va+2]:+5.2f} vxy {np.linalg.norm(X[k,va:va+2]):4.2f} m/s | wrist z {1e3*X[k,w+2]:5.0f} | jaws {1e3*X[k,M.T._qpos_adr(m,"jl")]:5.1f} {1e3*X[k,M.T._qpos_adr(m,"jr")]:5.1f} | '
          'pad gaps mm ' + ' '.join(f'{n} {1e3*v:5.1f}' for n, v in gp.items()) + ' | pad z rel A ' + ' '.join(f'{1e3*v:4.0f}' for v in hz.values()))
