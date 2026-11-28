"""Goals of the residual-premise test: from the K2 push plan of seed s (true law), freeze A's xy + quat and B's pose at the
final state, A's z = the stack height (goal z).  Saved for GripperCubeStackResZH (state layout of the H task)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import numpy as np
import mechlib as M
sys.path.insert(0, HERE)
import diag_tasks as DT
from simtools import sim_true
T = M.T; R = os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'results', 'nx', 'plans')
out = {}
for s in range(10):
  t = T.TASKS['GripperCubeStack'](s); X = sim_true(t, np.load(os.path.join(R, f'K2_GripperCubeStack_{s}.npz'))['us'])
  th = T.TASKS['GripperCubeStackH'](s); m = th.model; g = np.array(th.x_goal, float)
  a = T._qpos_adr(m, 'cubeA'); b = T._qpos_adr(m, 'cubeB')
  g[a:a + 2] = X[-1, a:a + 2]; g[a + 3:a + 7] = X[-1, a + 3:a + 7]; g[b:b + 7] = X[-1, b:b + 7]
  out[f's{s}'] = g
  print(f's{s}: A at {np.round(X[-1, a:a+3], 3)} -> goal {np.round(g[a:a+3], 3)}; A-B xy {1e3*np.linalg.norm(X[-1,a:a+2]-X[-1,b:b+2]):.0f} mm')
np.savez(os.path.join(HERE, 'resz_goals.npz'), **out)
