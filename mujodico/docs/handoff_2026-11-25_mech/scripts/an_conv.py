"""C-3 conversion losses (HANDOFF_curvature_and_patience.md 6): for the STRAD hand-offs of a dump set, the LFDDP iterates
after the hand-off: planning-model outcome (the iterate X is a consistent smoothed-law trajectory at its level) vs the
true-law rollout of the same controls.  Per seed: at the hand-off (ddp0) and at the LFDDP iterate whose planning metric is
lowest: planning metric / cube lift (mm), true metric / lift, true cube yaw change (deg) and max xy shift (mm) up to the
lift; events of the row.  Classes: L1 planning lifts (> 40 mm), true does not (< 20 mm); L2 neither lifts; L3 LFDDP
ended its first level within 5 iterations of the hand-off ('converged' at once); OK true lifts.
usage: an_conv.py <dir> <prefix> <Task> <seeds a,b,..> <logdir>   (run with the arm's ROUND_* env unset: judge = true law)"""
import sys, os, pickle, json, glob
import numpy as np
import mechlib as M
from simtools import sim_true, metric
D, pre, name, sd, logd = sys.argv[1:6]
seeds = [int(v) for v in sd.split(',')]
rows = {}
for f in glob.glob(os.path.join(logd, '*.txt')):
  for l in open(f):
    if l.startswith('{'):
      r = json.loads(l)
      if r['label'] == pre: rows[r['seed']] = r
def yaw(q): return np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
for s in seeds:
  recs = pickle.load(open(os.path.join(D, f'{pre}_{s}.pkl'), 'rb'))
  t = M.T.TASKS[name](s); m = t.model; a = int(m.jnt_qposadr[m.joint('cubeA').id])
  z0 = t.x_0[a + 2]
  d0 = [r for r in recs if r['kind'] == 'ddp0'][0]
  dd = [r for r in recs if r['kind'] == 'ddp']
  def both(X, U):
    X = np.asarray(X); U = np.asarray(U); Xt = sim_true(t, U)
    zp = 1e3 * (X[:, a + 2].max() - z0); zt = 1e3 * (Xt[:, a + 2].max() - z0)
    kl = int(np.argmax(Xt[:, a + 2] > z0 + 0.01)) if zt > 10 else len(Xt) - 1
    dy = yaw(Xt[kl, a + 3:a + 7]) - yaw(Xt[0, a + 3:a + 7]); dy = (dy + 180) % 360 - 180
    sh = 1e3 * np.linalg.norm(Xt[:kl + 1, a:a + 2] - Xt[0, a:a + 2], axis=1).max()
    return dict(p=round(metric(t, X[-1]), 4), zp=round(zp, 1), r=round(metric(t, Xt[-1]), 4), zt=round(zt, 1), yaw=round(dy, 1), shift=round(sh, 1))
  h = both(d0['X'], d0['U'])
  best = min(dd, key=lambda r: metric(t, np.asarray(r['X'])[-1])) if dd else None
  b = both(best['X'], best['U']) if best is not None else None
  ev = rows.get(s, {}).get('events', [])
  first_ev = next((e for e in ev if e[0] != 'handoff-cap' and not e[0].startswith('handoff')), None)
  cls = ('OK' if b and b['zt'] > 40 else 'L3' if first_ev and first_ev[1] <= 5 and 'converged' in first_ev[0]
         else 'L1' if b and b['zp'] > 40 and b['zt'] < 20 else 'L2')
  print(json.dumps(dict(seed=s, cls=cls, handoff=h, best_it=None if best is None else int(best['it']), best_sig=None if best is None else float(best['sig']),
                        best=b, n_ddp=len(dd), first_event=first_ev, final=round(rows.get(s, {}).get('true_goal', -1), 4))), flush=True)
