"""Screen stored plans for ejection / blow-up exploits (true-law replay): flags a plan if any free body leaves |x|,|y| > 0.5 m
or z > 0.5 m, or exceeds 3 m/s.  usage: sanity_tools.py <plans dir> [glob, default *.npz]"""
import os, sys, glob
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts'):
  sys.path.insert(0, os.path.join(R, p))
import numpy as np
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks  # noqa
from simtools import sim_true, metric
d = sys.argv[1]; pat = sys.argv[2] if len(sys.argv) > 2 else '*.npz'
for f in sorted(glob.glob(os.path.join(d, pat))):
  lab, rest = os.path.basename(f)[:-4].split('_', 1); task, s = rest.rsplit('_', 1)
  t = T.TASKS[task](int(s)); m = t.model; X = sim_true(t, np.load(f)['us'])
  bad = []
  for j in range(m.njnt):
    if m.jnt_type[j] != 0: continue
    a = m.jnt_qposadr[j]; v = m.nq + m.jnt_dofadr[j]
    p = X[:, a:a + 3]; sp = np.linalg.norm(X[:, v:v + 3], axis=1)
    if np.abs(p[:, :2]).max() > 0.5 or p[:, 2].max() > 0.5 or sp.max() > 3 or not np.isfinite(X).all():
      bad.append(f'{m.joint(j).name}: max|xy| {np.abs(p[:, :2]).max():.2f} m, max z {p[:, 2].max():.2f} m, max speed {sp.max():.1f} m/s')
  print(f"{'EXPLOIT' if bad else 'ok     '} {lab} {task} s{s} metric {metric(t, X[-1]):.4f} " + '; '.join(bad), flush=True)
