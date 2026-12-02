"""Penetration screen: for stored plans (true-law replay), the deepest point of any SOLID geom (box corners, capsule / cylinder ends
minus radius, spheres, ellipsoid / mesh bounding radius) of every free body below the table top (z = 0).  Flags plans whose objects
sink > 5 mm (e.g. the toast slab pivoting through the table).  usage: sink_screen.py <results dir with g.jsonl, plans/> LABEL ...
(only rows with true_goal < 0.05 are screened)."""
import os, sys, json
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np, mujoco
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks
from simtools import sim_true
G = mujoco.mjtGeom


def lowest(m, d, g):
  t = int(m.geom_type[g]); c = d.geom_xpos[g]; R = d.geom_xmat[g].reshape(3, 3); s = m.geom_size[g]
  if t == int(G.mjGEOM_BOX):
    return min((c + R @ (s * np.array([a, b, e])))[2] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1))
  if t in (int(G.mjGEOM_CAPSULE), int(G.mjGEOM_CYLINDER)):
    ends = [c + R @ np.array([0, 0, k * s[1]]) for k in (-1, 1)]
    if t == int(G.mjGEOM_CAPSULE):
      return min(e[2] for e in ends) - s[0]
    return min(e[2] for e in ends) - s[0] * np.sqrt(max(0.0, 1 - R[2, 2] ** 2))
  if t == int(G.mjGEOM_SPHERE):
    return c[2] - s[0]
  return c[2] - float(m.geom_rbound[g])


R_ = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(R_, 'g.jsonl'))]
labs = sys.argv[2:]
if labs == ['ALL']:
  labs = sorted({r['label'] for r in rows})
for lab in labs:
  for r in rows:
    if r['label'] != lab or r['true_goal'] >= float(os.environ.get('MAXM', '0.05')):
      continue
    f = os.path.join(R_, 'plans', f"{lab}_{r['task']}_{r['seed']}.npz")
    if not os.path.exists(f):
      continue
    t = T.TASKS[r['task']](r['seed']); m = t.model; d = mujoco.MjData(m); X = sim_true(t, np.load(f)['us'])
    solid = {int(G.mjGEOM_BOX), int(G.mjGEOM_CAPSULE), int(G.mjGEOM_CYLINDER), int(G.mjGEOM_SPHERE)}
    free = [int(m.jnt_bodyid[j]) for j in range(m.njnt) if int(m.jnt_type[j]) == 0]
    geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in free and int(m.geom_type[g]) in solid and int(m.geom_group[g]) < 3]
    worst, wg = 1.0, None
    for k in range(len(X)):
      d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
      for g in geoms:
        z = lowest(m, d, g)
        if z < worst:
          worst, wg = z, m.geom(g).name
    # 2026-11-30: free-body angular speed (peak) and the largest one-step spin-up (|w_k+1| - |w_k|): a one-step blow-up of the
    # true law (spatula flip: toast 0 -> 40 rad/s from a resting contact) shows as spin-up ~ peak.
    vw = [m.nq + int(m.jnt_dofadr[j]) + 3 for j in range(m.njnt) if int(m.jnt_type[j]) == 0]
    W = np.stack([np.linalg.norm(X[:, a:a + 3], axis=1) for a in vw], 1) if vw else np.zeros((len(X), 1))
    wmax = float(W.max()); jump = float(np.diff(W, axis=0).max()) if len(W) > 1 else 0.0
    flag = 'SINKS ' if worst < -0.005 else ('SPINS ' if wmax > float(os.environ.get('WMAX', '20')) else 'ok    ')
    print(f"{flag}{lab:10s} {r['task']:26s} s{r['seed']:<3d} metric {r['true_goal']:.4f} | deepest visible solid point {1e3*worst:6.1f} mm ({wg}) | |w| max {wmax:5.1f} rad/s, 1-step spin-up {jump:5.1f}", flush=True)
