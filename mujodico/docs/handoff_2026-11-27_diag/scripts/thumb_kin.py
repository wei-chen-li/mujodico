import os, sys
MECH = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech'
sys.path.insert(0, os.path.join(MECH, 'scripts'))
import numpy as np, mujoco
import mechlib as M
from simtools import sim_true
T = M.T
t = T.TASKS['AllegroBarLift'](0); m = t.model; d = mujoco.MjData(m)
bar = m.geom('bar').id
tips = {}
for g in range(m.ngeom):
  nm = m.geom(g).name; b = m.body(int(m.geom_bodyid[g])).name
  if m.geom_contype[g] or m.geom_conaffinity[g]:
    if any(b.startswith(f) for f in ('ff', 'mf', 'rf', 'th', 'palm')) or 'tip' in nm:
      tips.setdefault(b, []).append(g)
print('robot collision geoms by body:', {k: [m.geom(g).name for g in v] for k, v in tips.items()})
def gap(g):
  ft = np.zeros(6); return mujoco.mj_geomDistance(m, d, g, bar, 0.5, ft)
def tipgaps():
  return {b: min(gap(g) for g in gs) for b, gs in tips.items()}
x0 = np.asarray(t.x_0)
us = t.witness(); X = sim_true(t, us)
th = [m.joint(f'thj{i}').qposadr[0] for i in range(4)]
print('thumb joints start', np.round(x0[th], 2), 'witness end', np.round(X[-1, th], 2))
# witness frame where the pinch is just formed: first k where thumb gap < 2mm
for k in range(X.shape[0]):
  d.qpos[:] = X[k, :m.nq]; mujoco.mj_forward(m, d); G = tipgaps()
  thb = [b for b in G if b.startswith('th')]
  if min(G[b] for b in thb) < 0.002: kg = k; break
print('witness: thumb touches at step', kg)
Xg = X[kg].copy()
def sweep(xbase, label):
  print(f'-- {label}: interpolate thumb joints from start values to witness grasp values (others fixed)')
  for s in np.linspace(0, 1, 9):
    q = xbase[:m.nq].copy(); q[th] = (1 - s) * x0[th] + s * Xg[th]
    d.qpos[:] = q; mujoco.mj_forward(m, d); G = tipgaps()
    print(f'   s {s:.2f} thj {np.round(q[th],2)} ' + ' '.join(f'{b}:{1e3*v:6.1f}' for b, v in sorted(G.items())))
# 1) at the witness grasp wrist pose and bar pose, fingers as at grasp but thumb swept
sweep(Xg, 'witness grasp state')
# 2) at the witness grasp wrist pose but bar at start pose, all fingers open
xb = x0.copy(); w = m.joint('wx').qposadr[0]; xb[w:w+6] = Xg[w:w+6]
sweep(xb, 'witness wrist pose, fingers open (start), bar at start')
# 3) wrist offsets short of the pinch: does any thumb config reach the bar?
rng = np.random.default_rng(0); lo = m.jnt_range[[m.joint(f'thj{i}').id for i in range(4)]]
for off in (0.0, 0.02, 0.04, 0.06):
  for ax, nm in ((0, 'x'), (1, 'y'), (2, 'z')):
    xx = xb.copy(); xx[w + ax] += off if ax == 2 else -off if ax == 0 else off
    best = 1e9
    for _ in range(3000):
      q = xx[:m.nq].copy(); q[th] = rng.uniform(lo[:, 0], lo[:, 1]); d.qpos[:] = q; mujoco.mj_forward(m, d)
      best = min(best, min(gap(g) for b, gs in tips.items() if b.startswith('th') for g in gs))
    print(f'wrist offset {nm} {off*1e3:+.0f} mm from witness pinch pose: min thumb-bar gap over thumb joint space {1e3*best:.1f} mm')
