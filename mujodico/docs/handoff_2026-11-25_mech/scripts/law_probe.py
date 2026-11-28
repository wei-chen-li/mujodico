"""Smoothed planning law: pad normal force vs gap (static), cube and capsule, sig = 1 / 0.1 / 0.01.
Symmetric straddle at mid-height, robot and object at rest; hold controls."""
import sys, numpy as np
import mechlib as M
import jax, jax.numpy as jp
from reloc_lms import LMS_KW
from mujodico.examples.methods import IppasLiftedMultipleShooting

for name, rad, zc in (('GripperCubeLift', 0.025, 0.025), ('GripperCapsuleLift', 0.025, 0.04)):
  t = M.T.TASKS[name](0); m = t.model; nq = m.nq
  lms = IppasLiftedMultipleShooting(t, **LMS_KW); tr = lms.transcription; nu = m.nu
  ncf = tr.nw - nu
  k = M.setup(t)
  a = int(m.jnt_qposadr[m.joint('cubeA').id]); w = int(m.jnt_qposadr[m.joint('wx').id])
  jl, jr = int(m.jnt_qposadr[m.joint('jl').id]), int(m.jnt_qposadr[m.joint('jr').id])
  q0 = t.x_0[a + 3:a + 7]; ya = 0.0 if 'apsule' in name else float(2 * np.arctan2(q0[3], q0[0]))
  off = np.asarray(t.u_offset)
  law = jax.jit(lambda x, u, eps: -tr.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps))
  PADS = [i for i, (g1, g2) in enumerate(k['names']) if g1.startswith('pad')]
  print(name, 'base smoothing', tr.contact_smoothing)
  for sig in (1.0, 0.1, 0.01):
    out = []
    for gap in (0.0, 0.001, 0.002, 0.005, 0.010, 0.015, 0.030, 0.060):
      x = np.array(t.x_0, float); x[w:w + 2] = t.x_0[a:a + 2]; x[w + 2] = zc + 0.035; x[w + 5] = ya
      x[jl] = x[jr] = rad + gap
      u = np.concatenate([x[w:w + 6], [x[jl], x[jr]]]) - off
      c = np.asarray(law(jp.asarray(x), jp.asarray(u), jp.asarray(tr.contact_smoothing * sig)))
      F = M.world_forces(t, np.stack([x, x]), c[None])
      out.append((gap * 1e3, round(float(F['dist'][0, PADS].mean()) * 1e3, 2), np.round(F['fn'][0, PADS], 4).tolist()))
    print(' sig', sig, '| (jaw gap mm, mean dist mm, pad normal forces N):')
    for o in out: print('    ', o)
