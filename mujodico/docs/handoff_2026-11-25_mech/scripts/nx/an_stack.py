"""2026-11-27 (nx) stack outcome classes from the saved final plans (true-law rollout of 'us').
usage (repo root, .venv): an_stack.py <results dir> <label> [label ...]
Per seed: logged true metric, A's max lift (mm), the horizontal distance A travelled while still at table height (<5 mm up),
A's final distance to the goal xy and height error, B's displacement, and a class:
  SOLVED | PUSH (A slid >= 10 cm at table height, whatever happens after) | PLACED-OFF (A ends >= 4 cm up, i.e. on top of something, but off target) | CARRY (A lifted >= 2 cm at some stage
  and ends >= 2 cm from its start xy) | LIFT (lifted >= 2 cm, not carried) | PUSH (never lifted 2 cm, moved >= 2 cm) | NONE."""
import os, sys, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import mechlib as M
from simtools import sim_true

res, labels = sys.argv[1], sys.argv[2:]
rows = {}
for f in glob.glob(os.path.join(res, 'logs', 'log_*.txt')):
  for l in open(f, errors='ignore'):
    if l.startswith('{'):
      try:
        r = json.loads(l)
      except Exception:
        continue
      if 'true_ok' in r:
        rows[(r['label'], r['task'], r['seed'])] = r
for lab in labels:
  cnt = {}
  print(f'== {lab}')
  for (lb, task, seed), r in sorted(rows.items(), key=lambda kv: kv[0][2]):
    if lb != lab:
      continue
    pf = os.path.join(res, 'plans', f'{lab}_{task}_{seed}.npz')
    if not os.path.exists(pf):
      print(f'  s{seed}: no plan'); continue
    t = M.T.TASKS[task](seed); m = t.model
    a = M.T._qpos_adr(m, 'cubeA'); b = M.T._qpos_adr(m, 'cubeB')
    X = sim_true(t, np.load(pf)['us'])
    pa = X[:, a:a + 3]; pb = X[:, b:b + 3]; g = np.asarray(t.x_goal)[a:a + 3]
    z0 = pa[0, 2]; lift = 1e3 * (pa[:, 2].max() - z0)
    low = pa[:, 2] - z0 < 0.005
    push = 1e3 * np.linalg.norm(pa[low][-1, :2] - pa[0, :2]) if low.any() else 0.0
    dxy = 1e3 * np.linalg.norm(pa[-1, :2] - g[:2]); dz = 1e3 * (pa[-1, 2] - g[2])
    db = 1e3 * np.linalg.norm(pb[-1, :2] - pb[0, :2])
    moved = 1e3 * np.linalg.norm(pa[-1, :2] - pa[0, :2])
    if r['true_ok']:
      c = 'SOLVED'
    elif pa[-1, 2] - z0 > 0.04:
      c = 'PLACED-OFF'
    elif push > 100:   # A slid >= 10 cm along the table (most of the way to B) before any lift: the push basin; the
      c = 'PUSH'       # later 'lift' is A tipping / riding up against B's side
    elif lift > 20 and moved > 20:
      c = 'CARRY'
    elif lift > 20:
      c = 'LIFT'
    elif moved > 20:
      c = 'PUSH'
    else:
      c = 'NONE'
    cnt[c] = cnt.get(c, 0) + 1
    print(f'  s{seed:2d} {c:10s} metric {r["true_goal"]:.3f} | lift max {lift:5.1f} mm | push at table {push:5.1f} mm | '
          f'A to goal xy {dxy:5.1f} mm, z {dz:+6.1f} mm | B moved {db:4.1f} mm | its {r["it"] + r["ip_its"]}')
  print('  classes:', cnt)
