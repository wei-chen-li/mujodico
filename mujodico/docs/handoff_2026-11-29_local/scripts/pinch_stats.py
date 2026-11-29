"""Allegro pinch timing per stored plan (true law): first step with thumb AND a finger both < 2 mm from the bar, number of
such steps, bar lift at T, horizon.  usage: pinch_stats.py <plans dir> <label> <task> <seeds>"""
import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np, mujoco
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from simtools import sim_true
T = M.T
d, lab, task, seeds = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(',')]
tot = []
for s in seeds:
  f = os.path.join(d, f'{lab}_{task}_{s}.npz')
  if not os.path.exists(f): continue
  t = T.TASKS[task](s); m = t.model; dd = mujoco.MjData(m); ft = np.zeros(6); bar = m.geom('bar').id
  tips = {n: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == n and (m.geom_contype[g] or m.geom_conaffinity[g])] for n in ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')}
  us = np.load(f)['us']; X = sim_true(t, us); N = len(us); a = m.joint('bar').qposadr[0]
  G = []
  for k in range(N + 1):
    dd.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, dd)
    G.append([1e3 * min(mujoco.mj_geomDistance(m, dd, gg, bar, 0.5, ft) for gg in tips[n]) for n in ('th_tip', 'ff_tip', 'mf_tip', 'rf_tip')])
  G = np.array(G); pin = (G[:, 0] < 2) & (G[:, 1:].min(1) < 2)
  k1 = int(np.argmax(pin)) if pin.any() else -1
  lift = 1e3 * (X[-1, a + 2] - X[0, a + 2]); tot.append((k1 >= 0, k1, lift))
  print(f'{lab} s{s}: N {N} | first pinch k {k1:3d} | pinch steps {int(pin.sum()):3d} | bar lift @T {lift:6.1f} mm', flush=True)
print(f'== {lab}: pinch {sum(p for p, _, _ in tot)}/{len(tot)}, median first-pinch k {np.median([k for p, k, _ in tot if p]) if any(p for p,_,_ in tot) else -1}')
