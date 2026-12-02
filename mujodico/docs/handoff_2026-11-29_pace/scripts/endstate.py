"""end state of stack plans under the true law: A relative to B, B shift, approach geometry.  usage: endstate.py <plans dir> <label> <Task> <a:b>"""
import os, sys
H = 'mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts',
          'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts',
          'handoff_2026-11-29_local/scripts', 'handoff_2026-11-29_pace/scripts'):
  sys.path.insert(0, os.path.join(H, d))
os.environ['JAX_PLATFORMS'] = 'cpu'
import numpy as np
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks  # noqa
from simtools import sim_true
D, lab, task, rng = sys.argv[1:5]; a_, b_ = map(int, rng.split(':'))
for s in range(a_, b_):
  f = os.path.join(D, f'{lab}_{task}_{s}.npz')
  if not os.path.exists(f): continue
  t = T.TASKS[task](s); us = np.load(f)['us']; X = np.asarray(sim_true(t, us))
  a = T._qpos_adr(t.model, 'cubeA'); b = T._qpos_adr(t.model, 'cubeB')
  pa, pb = X[:, a:a + 3], X[:, b:b + 3]; rel = pa - pb
  dxy = np.linalg.norm(rel[:, :2], axis=1)
  near = np.where(dxy < 0.06)[0]; k0 = near[0] if len(near) else None
  bshift = np.linalg.norm(pb[-1, :2] - pb[0, :2]) * 1e3
  print(f"{lab} s{s:2d}: A-B final dxy {dxy[-1]*1e3:5.0f} mm dz {rel[-1,2]*1e3:5.1f} mm | B shifted {bshift:4.0f} mm | "
        f"A max z {pa[:,2].max()*1e3:5.1f} | first within 60 mm of B at k {k0} with A bottom {((pa[k0,2]-0.025)*1e3 if k0 is not None else float('nan')):5.1f} mm "
        f"(B top 50) | A min dxy to B {dxy.min()*1e3:4.0f} mm")
