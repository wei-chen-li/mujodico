"""Allegro conversion diagnosis (2026-11-28): geometry of the first-exploration iterates around the stage switch.
usage (repo root): allegro_stages.py <dump dir> <label> <seeds>"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-27_diag', 'scripts'))
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], sys.argv[3]]
import numpy as np, mujoco
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import mechlib as M
import diag_tasks  # noqa
sys.path.insert(0, HERE)
import fix_tasks  # noqa
from simtools import sim_true
T = M.T
d, lab = sys.argv[1], sys.argv[2]
for s in [int(v) for v in sys.argv[3].split(',')]:
  recs = pickle.load(open(os.path.join(d, f'{lab}_{s}.pkl'), 'rb'))
  ip = []
  for rec in recs:
    if rec['kind'] != 'ip' or (ip and rec['it'] < ip[-1]['it']):
      break
    ip.append(rec)
  t = T.TASKS['AllegroBarLift'](s); m = t.model; dd = mujoco.MjData(m); bar = m.geom('bar').id; ft = np.zeros(6)
  tips = {n: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == n and (m.geom_contype[g] or m.geom_conaffinity[g])] for n in ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')}
  a = m.joint('bar').qposadr[0]
  def geo(X):
    best = None
    for k in range(X.shape[0]):
      dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
      G = {n: min(mujoco.mj_geomDistance(m, dd, g, bar, 0.5, ft) for g in gs) for n, gs in tips.items()}
      th = G['th_tip']; fi = min(G['ff_tip'], G['mf_tip'], G['rf_tip']); sc = max(th, fi)
      if best is None or sc < best[0]:
        best = (sc, k, th, fi)
    return best, 1e3 * (X[:, a + 2].max() - X[0, a + 2]), 1e3 * np.linalg.norm(X[-1, a:a + 2] - X[0, a:a + 2])
  idx = sorted(set([0, len(ip) // 4] + [i for i in range(len(ip)) if 150 <= ip[i]['it'] <= 175] + [len(ip) - 1]))
  print(f'== {lab} s{s}: {len(ip)} first-exploration records')
  for i in idx:
    r = ip[i]; X = np.asarray(r['X']); (sc, k, th, fi), lz, dxy = geo(X)
    U = np.asarray(r['Uro'])[:, :t.nu]; Xt = sim_true(t, U); (sct, kt, tht, fit), lzt, dxyt = geo(Xt)
    print(f"  it {int(r['it']):3d} p {float(r['p']):.3f} r {float(r['r']):.3f} | PLAN best opposed stage {k:2d} thumb {1e3*th:5.1f} finger {1e3*fi:5.1f} bar lift {lz:5.1f} slide {dxy:5.1f} "
          f"| TRUE thumb {1e3*tht:5.1f} finger {1e3*fit:5.1f} bar lift {lzt:5.1f} slide {dxyt:5.1f} mm", flush=True)
