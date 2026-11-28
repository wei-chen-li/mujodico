"""Item 4 census (2026-11-27 diag): AllegroBarLift first-exploration dumps -> wrist approach to the witness pinch pose.
usage (repo root): allegro_census.py <dump dir> <label> [a:b]
Per seed, for the LAST first-exploration iterate (planning states X) and for the TRUE-law rollout of its read-out controls:
the stage of closest wrist approach to the witness pinch pose in the bar frame (distance in x-z only; along the bar does
not matter), dx / dz there, thumb and nearest-finger gap at that stage, min thumb gap over all stages, and 'opposed' =
some stage with the thumb AND a finger within 6 mm of the bar.  Summary: wrist within 20 mm (x-z), opposed, thumb < 6 mm."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, HERE)
import diag_tasks  # noqa
from simtools import sim_true
T = M.T
ddir, lab = sys.argv[1], sys.argv[2]
a_, b_ = map(int, (sys.argv[3] if len(sys.argv) > 3 else '0:10').split(':'))
WIT = {}


def analyse(t, X, rel_w):
  m = t.model; d = mujoco.MjData(m); bar = m.geom('bar').id; ft = np.zeros(6)
  tips = {n: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == n and (m.geom_contype[g] or m.geom_conaffinity[g])]
          for n in ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')}
  w = m.joint('wx').qposadr[0]; a = m.joint('bar').qposadr[0]
  G = []
  for k in range(X.shape[0]):
    d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
    G.append({n: min(mujoco.mj_geomDistance(m, d, g, bar, 0.5, ft) for g in gs) for n, gs in tips.items()})
  rel = X[:, w:w + 3] - X[:, a:a + 3]
  dxz = np.linalg.norm((rel - rel_w)[:, [0, 2]], axis=1)
  k = int(np.argmin(dxz))
  th = np.array([g['th_tip'] for g in G]); fi = np.array([min(g['ff_tip'], g['mf_tip'], g['rf_tip']) for g in G])
  opp = bool(np.any((th < 0.006) & (fi < 0.006)))
  return dict(k=k, dxz=1e3 * dxz[k], dx=1e3 * (rel - rel_w)[k, 0], dz=1e3 * (rel - rel_w)[k, 2], th=1e3 * th[k], fi=1e3 * fi[k],
              thmin=1e3 * th.min(), opp=opp, barz=1e3 * (X[:, a + 2].max() - X[0, a + 2]))


summ = {'plan': [], 'true': []}
for s in range(a_, b_):
  f = os.path.join(ddir, f'{lab}_{s}.pkl')
  if not os.path.exists(f):
    continue
  t = T.TASKS['AllegroBarLift'](s); m = t.model
  if s not in WIT:
    Xw = sim_true(t, t.witness()); bar = m.geom('bar').id; d = mujoco.MjData(m); ft = np.zeros(6)
    th = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == 'th_tip' and (m.geom_contype[g] or m.geom_conaffinity[g])]
    for kg in range(Xw.shape[0]):
      d.qpos[:] = Xw[kg, :m.nq]; mujoco.mj_kinematics(m, d)
      if min(mujoco.mj_geomDistance(m, d, g, bar, 0.5, ft) for g in th) < 0.002:
        break
    w = m.joint('wx').qposadr[0]; a = m.joint('bar').qposadr[0]
    WIT[s] = Xw[kg, w:w + 3] - Xw[kg, a:a + 3]
  recs = pickle.load(open(f, 'rb')); first = []
  for rec in recs:
    if rec['kind'] != 'ip' or (first and rec['it'] < first[-1]['it']):
      break
    first.append(rec)
  rec = first[-1]
  Xp = np.asarray(rec['X']); U = np.asarray(rec['Uro'])[:, :t.nu]; Xt = sim_true(t, U)
  out = []
  for kind, X in (('plan', Xp), ('true', Xt)):
    r = analyse(t, X, WIT[s]); summ[kind].append(r)
    out.append(f"{kind}: stage {r['k']:2d} wrist-pinch xz {r['dxz']:5.1f} mm (dx {r['dx']:+5.0f} dz {r['dz']:+5.0f}) thumb {r['th']:5.1f} finger {r['fi']:5.1f} "
               f"| min thumb {r['thmin']:5.1f} opposed {'Y' if r['opp'] else 'n'} bar lift {r['barz']:5.1f}")
  print(f'{lab} s{s} it {int(rec["it"])} r {float(rec["r"]):.3f} | ' + ' || '.join(out), flush=True)
for kind, L in summ.items():
  if L:
    print(f'== {lab} {kind}: n {len(L)} | wrist within 20 mm (x-z) {sum(r["dxz"] <= 20 for r in L)} | opposed (thumb & finger < 6 mm) {sum(r["opp"] for r in L)} '
          f'| thumb ever < 6 mm {sum(r["thmin"] < 6 for r in L)} | median wrist dist {np.median([r["dxz"] for r in L]):.1f} mm | bar lifted > 5 mm {sum(r["barz"] > 5 for r in L)}')
