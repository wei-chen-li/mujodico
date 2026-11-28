import os, sys, pickle
MECH = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech'
sys.path.insert(0, os.path.join(MECH, 'scripts'))
import numpy as np, mujoco
import mechlib as M
from simtools import sim_true
T = M.T
for seed in range(10):
  t = T.TASKS['AllegroBarLift'](seed); m = t.model; d = mujoco.MjData(m); bar = m.geom('bar').id
  tips = {n: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == n and (m.geom_contype[g] or m.geom_conaffinity[g])] for n in ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')}
  def gaps(q):
    d.qpos[:] = q; mujoco.mj_forward(m, d); ft = np.zeros(6)
    return {n: min(mujoco.mj_geomDistance(m, d, g, bar, 0.5, ft) for g in gs) for n, gs in tips.items()}
  w = m.joint('wx').qposadr[0]; a = m.joint('bar').qposadr[0]
  Xw = sim_true(t, t.witness())
  kg = next(k for k in range(Xw.shape[0]) if gaps(Xw[k, :m.nq])['th_tip'] < 0.002)
  recs = pickle.load(open(os.path.join(MECH, 'results/al', f'ABa_{seed}.pkl'), 'rb'))
  first = [r for r in recs if r['kind'] == 'ip']
  X = np.asarray(first[-1]['X'])
  # stage of closest wrist approach to the witness pinch pose (bar frame: relative wrist - bar position)
  rel_w = Xw[kg, w:w+3] - Xw[kg, a:a+3]
  rel = X[:, w:w+3] - X[:, a:a+3]
  k = int(np.argmin(np.linalg.norm(rel - rel_w, axis=1)))
  G = gaps(X[k, :m.nq]); Gs = gaps(np.r_[X[k, :w], Xw[kg, w:w+6], X[k, w+6:m.nq]][:m.nq])
  dw = 1e3 * (rel[k] - rel_w)
  print(f's{seed} first-exploration iterate {int(first[-1]["it"])}: closest stage {k}: wrist - pinch pose (bar frame) dx {dw[0]:+5.0f} dy {dw[1]:+5.0f} dz {dw[2]:+5.0f} mm, '
        f'wrist rot dev {np.degrees(np.abs(X[k, w+3:w+6]-Xw[kg, w+3:w+6])).max():.0f} deg | gaps mm ' + ' '.join(f'{n[:2]} {1e3*v:5.1f}' for n, v in G.items()) +
        f' | thumb joints {np.round(X[k, [m.joint(f"thj{i}").qposadr[0] for i in range(4)]], 2)}')
