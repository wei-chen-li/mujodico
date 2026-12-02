import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
for task in ('GripperBlock30G1H', 'GripperBlockC30G1H'):
  t = T.TASKS[task](0); m = t.model; a = T._qpos_adr(m, 'cubeA'); d = mujoco.MjData(m)
  x = np.array(t.x_0); x[a:a + 7] = np.asarray(t.x_goal)[a:a + 7]; x[a + 2] += 0.002
  d.qpos[:] = x[:m.nq]; mujoco.mj_forward(m, d)
  for _ in range(100): mujoco.mj_step(m, d)
  names = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
  print(task, 'native MuJoCo: A z after 100 steps %.1f mm' % (1e3 * d.qpos[a + 2]), 'ncon', d.ncon, sorted({(names(c.geom1), names(c.geom2)) for c in d.contact[:d.ncon]})[:6])
  print('  ngeom', m.ngeom, 'nconmax?', getattr(m.opt, 'nconmax', None), 'cubeB ca', m.geom_conaffinity[m.geom('cubeB').id], 'A corner ct', [m.geom_contype[i] for i in range(m.ngeom) if (names(i) or '').startswith('cubeA_c')])
  # what contacts does the solver's transcription enumerate?
  from mujodico.examples.methods import IppasLiftedMultipleShooting
  lm = IppasLiftedMultipleShooting(t); tr = lm.transcription
  for k in ('pairs', 'contact_pairs', 'geom_pairs', 'n_contacts', 'nc'):
    if hasattr(tr, k): v = getattr(tr, k); print('  transcription.', k, (len(v) if hasattr(v, '__len__') else v))
  print('  transcription attrs with pair/contact:', [k for k in dir(tr) if 'pair' in k.lower() or 'contact' in k.lower()][:12])
