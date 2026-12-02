"""Launch signature: steps where the cube's speed rises by > 0.5 m/s within ONE step starting from < 0.15 m/s; plus the largest
one-step speed rise (converted to the equivalent force on the cube) and where the peak speed happens.  usage: jumps.py <dir> <Task> <label> ..."""
import os, sys, glob
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
D, task = sys.argv[1], sys.argv[2]
for lab in sys.argv[3:]:
  out = []
  for f in sorted(glob.glob(os.path.join(D, f'{lab}_{task}_*.npz')), key=lambda p: int(p.rsplit('_', 1)[1][:-4])):
    s = int(f.rsplit('_', 1)[1][:-4]); t = T.TASKS[task](s); m = t.model; X = np.asarray(sim_true(t, np.load(f)['us']))
    va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id]); v = np.linalg.norm(X[:, va:va + 3], axis=1); dv = np.diff(v)
    launches = int(np.sum((dv > 0.5) & (v[:-1] < 0.15))); k = int(np.argmax(dv)); dt = float(m.opt.timestep)
    mass = float(m.body_mass[m.body('cubeA').id])
    out.append(f's{s}: vmax {v.max():.2f} | launches {launches} | max 1-step rise {dv[k]:.2f} m/s at k{k} (={mass*dv[k]/dt:.0f} N) from {v[k]:.2f}')
  print(f'{lab} ({task}):\n   ' + '\n   '.join(out), flush=True)
