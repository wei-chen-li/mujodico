"""Grasped starts (2026-11-27 diag): from the Pregrasp60 scene (jaws open around A at the grasp pose), close the jaws under
the TRUE law and let it settle; the state at SETTLE_K is the start of Gripper{Cube}{Stack,Carry}Grasped (grasped_x0.npz).
Then certify a scripted witness for both grasped tasks (lift above B, move, turn, lower / lift + move), true law.
usage (repo root): .venv/bin/python make_grasped.py [nseeds]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import numpy as np
import mechlib as M
sys.path.insert(0, HERE)
import diag_tasks as DT
from simtools import keyframes, sim_true
T = M.T
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SETTLE_K = 12   # 0.6 s: jaws closed by 0.3 s, 0.3 s to settle
out = {}
for s in range(NS):
  t = T.TASKS['GripperCubeStackPregrasp60'](s); m = t.model
  us = keyframes(t, [(0.3, dict(a_grip=0.0)), (3.0, {})])
  X = sim_true(t, us)
  a = T._qpos_adr(m, 'cubeA'); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id])
  xs = X[SETTLE_K]
  jl, jr = xs[T._qpos_adr(m, 'jl')], xs[T._qpos_adr(m, 'jr')]
  dA = 1e3 * np.linalg.norm(xs[a:a + 3] - X[0, a:a + 3]); vmax = np.abs(X[SETTLE_K - 2:SETTLE_K + 1, m.nq:]).max()
  print(f's{s}: jaws {1e3*jl:.1f} / {1e3*jr:.1f} mm, A moved {dA:.2f} mm, max |v| last 3 steps {vmax:.2e}, '
        f'A still after 2 s more: {1e3*np.linalg.norm(X[-1, a:a+3]-xs[a:a+3]):.2f} mm')
  out[f's{s}'] = xs
np.savez(os.path.join(HERE, 'grasped_x0.npz'), **out)
DT._GX0.clear()
print('saved grasped_x0.npz')
h = T.CUBE_H


def wit(t, tries=3):
  m = t.model; a = T._qpos_adr(m, 'cubeA'); g = np.asarray(t.x_goal)[a:a + 3]
  qg = np.asarray(t.x_goal)[a + 3:a + 7]; yg = 2 * np.arctan2(qg[3], qg[0]); yg = (yg + np.pi) % (2 * np.pi) - np.pi
  stack = 'Stack' in type(t).__name__
  zw = lambda zc: zc + 0.035
  d = np.zeros(3)
  for _ in range(tries):
    if stack:
      kf = [(0.5, dict(a_wz=zw(3 * h) + 0.03)), (1.4, dict(a_wx=g[0] + d[0], a_wy=g[1] + d[1], a_wrz=yg)),
            (1.9, dict(a_wz=zw(g[2]) + 0.003 + d[2]))]
    else:
      kf = [(0.6, dict(a_wz=zw(g[2]) + d[2])), (1.6, dict(a_wx=g[0] + d[0], a_wy=g[1] + d[1]))]
    us = keyframes(t, kf); X = sim_true(t, us)
    d += g - X[-1, a:a + 3]
  return us, X


import json
for name in ('GripperCubeCarryGrasped', 'GripperCubeStackGrasped'):
  res = []
  for s in range(min(NS, 10)):
    t = T.TASKS[name](s); us, X = wit(t)
    Qm = np.asarray(t.metric_Q); g = np.asarray(t.x_goal)
    from mujodico.examples.methods import util
    met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
    K = 5; held = max(met(X[k]) for k in range(X.shape[0] - K - 1, X.shape[0]))
    z0 = np.asarray(sim_true(t, np.zeros((t.horizon, t.nu))))
    res.append((s, met(X[-1]), held, met(z0[-1])))
    print(f'{name} s{s}: witness metric {met(X[-1]):.4f}, held (last {K+1}) {held:.4f}; zero controls {met(z0[-1]):.3f}', flush=True)
  print(name, 'witness solved', sum(r[1] < 0.01 for r in res), '/', len(res), '| held', sum(r[2] < 0.01 for r in res))
