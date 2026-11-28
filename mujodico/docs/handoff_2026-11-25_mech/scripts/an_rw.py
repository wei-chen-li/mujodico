"""Reweighted carry / stack plans (2026-11-26): true rollout of each saved plan; A's max lift, final dz, final xy error to
the goal, distance to B (stack), tilt; the BASE task's metric (original weights) next to the variant's own."""
import sys, glob, os, re
import numpy as np
import mechlib as M
from simtools import sim_true, metric
T = M.T
D = sys.argv[1]
for p in sorted(glob.glob(os.path.join(D, 'plans', '*.npz'))):
  lab, name, seed = re.match(r'(.+?)_(Gripper\w+?)_(\d+)\.npz', os.path.basename(p)).groups(); seed = int(seed)
  base = re.sub(r'(Z\d+)?(XYT)?$', '', name)
  t = T.TASKS[name](seed); tb = T.TASKS[base](seed); m = t.model; a = T._qpos_adr(m, 'cubeA'); b = T._qpos_adr(m, 'cubeB')
  X = sim_true(t, np.load(p)['us']); z0 = X[0, a + 2]; g = np.asarray(t.x_goal)
  q = X[-1, a + 3:a + 7]; tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))
  print(f'{lab:9s} s{seed:2d} | own metric {metric(t, X[-1]):7.3f} base metric {metric(tb, X[-1]):6.3f} | A max lift {1e3 * (X[:, a + 2].max() - z0):5.1f} '
        f'final dz {1e3 * (X[-1, a + 2] - z0):6.1f} (goal {1e3 * (g[a + 2] - z0):4.0f}) | xy err {1e3 * np.linalg.norm(X[-1, a:a + 2] - g[a:a + 2]):5.1f} mm '
        f'(start {1e3 * np.linalg.norm(X[0, a:a + 2] - g[a:a + 2]):5.1f}) | A-B xy {1e3 * np.linalg.norm(X[-1, a:a + 2] - X[-1, b:b + 2]):5.1f} | tilt {tilt:5.1f}')
