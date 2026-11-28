"""Plan classification by what the object actually does under the TRUE law (2026-11-27 diag).
usage (repo root): classify.py <plans dir> <label> <judge Task> <a:b> [plan task name, default = judge Task] [--held-k K]
Per plan: metric at T (the task's success metric); HELD metric = max of the metric over the last K+1 states (K=5);
PERSIST metric = max of the metric over K more steps AFTER T with the last command held (does the goal state last?);
steps with BOTH jaws within 3 mm of A ('held'); steps A is AIRBORNE (no geom of A within 3 mm of the table or of B --
a tipped cube is not airborne); held AND airborne; speed of A at T. Classes:
  SOLVED-HELD     metric at T < 0.01 and held metric < 0.01 (at the goal for the last K*dt)
  SOLVED-PERSIST  metric at T < 0.01, persist metric < 0.01, held >= 0.01 (arrives late, but stays)
  SOLVED-TRANSIENT metric at T < 0.01, persist >= 0.01 (passes through the goal)
  CARRY           >= 5 steps held and airborne
  FLICK           A airborne and not held at T, held-and-airborne < 5 steps
  PUSH            A moved >= 20 mm (xy) during steps it was not held
  NONE            otherwise"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, HERE)
import diag_tasks  # noqa
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-28_fixes', 'scripts'))
try:
  import fix_tasks  # noqa: 2026-11-28 variants
except Exception as _e:
  print('fix_tasks not imported:', _e)
from simtools import sim_true
from mujodico.examples.methods import util
T = M.T


def classify(t, us, K=5):
  m = t.model; dd = mujoco.MjData(m); ft = np.zeros(6)
  X = sim_true(t, us)
  Qm = np.asarray(t.metric_Q); g = np.asarray(t.x_goal)
  met = lambda x: float(util.state_cost(Qm, g, x, t.quaternion_w_idxs))
  mT = met(X[-1]); held = max(met(X[k]) for k in range(X.shape[0] - K - 1, X.shape[0]))
  a = T._qpos_adr(m, 'cubeA'); va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id])
  ga = [g_ for g_ in range(m.ngeom) if m.body(int(m.geom_bodyid[g_])).name == 'cubeA' and m.geom_conaffinity[g_] & 1]
  L = [m.geom(n).id for n in ('pad0', 'pad1')]; R = [m.geom(n).id for n in ('padr0', 'padr1')]
  sup = [g_ for g_ in range(m.ngeom) if m.geom(g_).name == 'table' or m.body(int(m.geom_bodyid[g_])).name == 'cubeB']
  allA = [g_ for g_ in range(m.ngeom) if m.body(int(m.geom_bodyid[g_])).name == 'cubeA']
  z0 = X[0, a + 2]; H = np.zeros(X.shape[0], bool); air = np.zeros(X.shape[0], bool)
  for k in range(X.shape[0]):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
    gl = min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in L for j in ga)
    gr = min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in R for j in ga)
    H[k] = gl < 0.003 and gr < 0.003
    air[k] = min(mujoco.mj_geomDistance(m, dd, i, j, 0.2, ft) for i in allA for j in sup) > 0.003
  # persistence: K more steps after T with the last command held
  Xp = sim_true(t, np.repeat(np.asarray(us)[-1:], t.horizon, 0), x0=X[-1])
  persist = max(met(Xp[k]) for k in range(0, K + 1))
  dxy = np.linalg.norm(np.diff(X[:, a:a + 2], axis=0), axis=1)
  free = ~(H[1:] & H[:-1])
  push = 1e3 * dxy[free].sum()
  ha = int((H & air).sum()); vT = float(np.linalg.norm(X[-1, va:va + 3]))
  if mT < 0.01:
    c = 'SOLVED-HELD' if held < 0.01 else ('SOLVED-PERSIST' if persist < 0.01 else 'SOLVED-TRANSIENT')
  elif ha >= 5:
    c = 'CARRY'
  elif air[-1] and not H[-1]:
    c = 'FLICK'
  elif push >= 20:
    c = 'PUSH'
  else:
    c = 'NONE'
  return dict(cls=c, mT=mT, held=held, persist=persist, n_held=int(H.sum()), n_air=int(air.sum()), n_held_air=ha, vT=vT, push=push,
              lift=1e3 * float((X[:, a + 2] - z0).max()))


if __name__ == '__main__':
  args = [x for x in sys.argv[1:] if not x.startswith('--')]
  K = int(sys.argv[sys.argv.index('--held-k') + 1]) if '--held-k' in sys.argv else 5
  if '--held-k' in sys.argv:
    args.remove(str(K))
  pdir, lab, judge, rng = args[:4]; ptask = args[4] if len(args) > 4 else judge
  a_, b_ = map(int, rng.split(':'))
  cnt = {}
  for s in range(a_, b_):
    f = os.path.join(pdir, f'{lab}_{ptask}_{s}.npz')
    if not os.path.exists(f):
      continue
    t = T.TASKS[judge](s); us = np.load(f)['us']
    if us.shape[0] != t.horizon:
      print(f'  s{s}: horizon mismatch {us.shape}'); continue
    r = classify(t, us, K)
    cnt[r['cls']] = cnt.get(r['cls'], 0) + 1
    print(f"  {lab} s{s:2d} {r['cls']:11s} metric@T {r['mT']:.4f} held {r['held']:.4f} persist {r['persist']:.4f} | jaws-on {r['n_held']:2d} airborne {r['n_air']:2d} "
          f"held+air {r['n_held_air']:2d} | v_T {r['vT']:.2f} m/s | max lift {r['lift']:5.1f} mm | push {r['push']:5.0f} mm", flush=True)
  print(f'== {lab} {judge} {rng}: ' + ', '.join(f'{k} {v}' for k, v in sorted(cnt.items())), flush=True)
