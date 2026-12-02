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
def metric(t, x):
  e = np.asarray(x) - np.asarray(t.x_goal); return float(e @ np.asarray(t.Q) @ e)
for name in ['GripperCubeStackSymH', 'GripperCubeStackSymFixBH', 'GripperCubeStackSymPlat15H', 'GripperCubeStackSymShelf15H',
             'GripperCubeStackSymMuA15H', 'GripperCubeStackSymMassA3H', 'GripperCubeStackSymPlat15HHeavy100']:
  t = T.TASKS[name](3); m = t.model; a = T._qpos_adr(m, 'cubeA'); b = T._qpos_adr(m, 'cubeB')
  N = 40; us = np.zeros((N, m.nu))
  # (1) A at the goal; (2) A on top 6 cm off centre toward A's start (platform only)
  out = []
  for off in (0.0, 0.06):
    x0 = np.array(t.x_0, float); x0[a:a + 7] = np.asarray(t.x_goal)[a:a + 7]; x0[a + 2] += 0.002   # exact tangency gives a degenerate sphere-box normal (NaN)
    d = np.asarray(t.x_0)[a:a + 2] - np.asarray(t.x_0)[b:b + 2]; x0[a:a + 2] += off * d / np.linalg.norm(d)
    X = np.asarray(sim_true(t, us, x0=x0)); out.append((X[-1, a:a + 3] - x0[a:a + 3]) * 1e3)
  # (3) ideal push end: A on the table against B's side facing A's start, goal yaw
  pb = np.asarray(t.x_0)[b:b + 3]; d = np.asarray(t.x_0)[a:a + 2] - pb[:2]; d /= np.linalg.norm(d)
  half = m.geom_size[m.geom('cubeB').id][0]
  xp = np.array(t.x_0, float); xp[a:a + 2] = pb[:2] + d * (half + 0.025 / max(abs(d[0]), abs(d[1]))); xp[a + 3:a + 7] = np.asarray(t.x_goal)[a + 3:a + 7]
  m0, mp = metric(t, t.x_0), metric(t, xp)
  print(f'{name:36s} rest@goal drift {np.round(out[0],1)} mm | 6cm-off drift {np.round(out[1],1)} mm | start metric {m0:.3f}, ideal-push end {mp:.3f} '
        f'-> push removes {100*(1-mp/m0):.0f}% | A mass {m.body_mass[m.body("cubeA").id]:.2f}', flush=True)
