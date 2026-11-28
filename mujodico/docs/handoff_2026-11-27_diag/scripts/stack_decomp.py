"""Decompose the GripperCubeStack success metric (A xy, A z, A yaw, A vel, B pos/rot/vel) at t=0 and at the end of stored plans."""
import os, sys, json, glob
MECH = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech'
sys.path.insert(0, os.path.join(MECH, 'scripts'))
import numpy as np
import mechlib as M
from simtools import sim_true
res = os.path.join(MECH, 'results', 'nx')
labels = sys.argv[1:] or ['K2', 'KZ10', 'KPJMR']
rows = {}
for f in glob.glob(os.path.join(res, 'logs', 'log_*.txt')):
  for l in open(f, errors='ignore'):
    if l.startswith('{'):
      try: r = json.loads(l)
      except Exception: continue
      if 'true_ok' in r: rows[(r['label'], r['task'], r['seed'])] = r
def parts(t, x):
  m = t.model; Q = np.asarray(t.metric_Q); g = np.asarray(t.x_goal)
  a = M.T._qpos_adr(m, 'cubeA'); b = M.T._qpos_adr(m, 'cubeB')
  va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id]); vb = m.nq + int(m.jnt_dofadr[m.joint('cubeB').id])
  e = x - g
  q = lambda i: Q[i, i] * e[i] ** 2
  rot = lambda i: np.mean(np.diag(Q)[i:i + 4]) * (1 - (x[i:i+4] @ g[i:i+4] / np.linalg.norm(x[i:i+4])) ** 2)
  d = dict(Axy=q(a) + q(a + 1), Az=q(a + 2), Ayaw=rot(a + 3), Avel=sum(q(va + k) for k in range(6)),
           Bpos=q(b) + q(b + 1) + q(b + 2), Brot=rot(b + 3), Bvel=sum(q(vb + k) for k in range(6)))
  d['tot'] = sum(d.values()); return d
fmt = lambda d: ' '.join(f'{k} {v:.3f}' for k, v in d.items())
print('== start state (zero-progress) decomposition, seeds 0-19')
acc = []
for s in range(20):
  t = M.T.TASKS['GripperCubeStack'](s); d = parts(t, np.asarray(t.x_0)); acc.append(d)
  m = t.model; a = M.T._qpos_adr(m, 'cubeA'); b = M.T._qpos_adr(m, 'cubeB'); x0 = np.asarray(t.x_0)
  ya = 2*np.arctan2(x0[a+6], x0[a+3]); yb = 2*np.arctan2(x0[b+6], x0[b+3])
  print(f' s{s:2d} {fmt(d)} | xy dist {1e3*np.linalg.norm(x0[a:a+2]-x0[b:b+2]):.0f} mm, required yaw {np.degrees(yb+np.pi/2-ya):.0f} deg')
k = acc[0].keys(); print(' mean', ' '.join(f'{kk} {np.mean([d[kk] for d in acc]):.3f}' for kk in k))
for lab in labels:
  print(f'== {lab} final-state decomposition (true-law rollout of the stored plan)')
  acc = []
  for (lb, task, seed), r in sorted(rows.items(), key=lambda kv: kv[0][2]):
    if lb != lab: continue
    pf = os.path.join(res, 'plans', f'{lab}_{task}_{seed}.npz')
    if not os.path.exists(pf): continue
    t = M.T.TASKS[task](seed); X = sim_true(t, np.load(pf)['us']); d = parts(t, X[-1]); acc.append(d)
    m = t.model; w = M.T._qpos_adr(m, 'wrz'); a = M.T._qpos_adr(m, 'cubeA')
    yawA = np.degrees(np.unwrap(2*np.arctan2(X[:, a+6], X[:, a+3])))
    print(f' s{seed:2d} logged {r["true_goal"]:.3f} {fmt(d)} | wrist yaw range {np.degrees(np.ptp(X[:, w])):.0f} deg, A yaw change {yawA[-1]-yawA[0]:+.0f} deg')
  if acc: print(' mean', ' '.join(f'{kk} {np.mean([d[kk] for d in acc]):.3f}' for kk in acc[0]))
