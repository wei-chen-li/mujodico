"""Phase-2 start plans from a rounded-geometry phase 1: <out>/<label>_<seed>.npz with us = the phase-1 incumbent if its
(rounded-judge) metric is below `thr`, else the working plan.  Also prints the TRUE-law (sharp cube) metric of that plan and
the class of its true rollout (census classes: FAR / ONE / SAME / STRAD) = what phase 2 starts from.
usage: prep_phase2.py <RESDIR of phase 1> <label> <Task> <out_dir> [thr=0.3]"""
import os, sys, glob, json
import numpy as np
os.environ.pop('ROUND_GJ', None)          # analysis in the TRUE geometry
import mechlib as M
from simtools import sim_true, metric
D, lab, name, out = sys.argv[1:5]; thr = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
os.makedirs(out, exist_ok=True)
rows = {}
for f in glob.glob(os.path.join(D, 'logs', '*.txt')):
  for l in open(f):
    if l.startswith('{'):
      r = json.loads(l)
      if r['label'] == lab: rows[r['seed']] = r
for s, r in sorted(rows.items()):
  p = os.path.join(D, 'plans', f'{lab}_{name}_{s}.npz')
  if not os.path.exists(p): continue
  P = np.load(p); use = 'inc' if r['true_goal'] < thr or 'us_work' not in P.files else 'work'
  us = P['us'] if use == 'inc' else P['us_work']
  np.savez(os.path.join(out, f'{lab}_{s}.npz'), us=us)
  t = M.T.TASKS[name](s); X = sim_true(t, us); k = M.setup(t)
  PL = [i for i, (g1, g2) in enumerate(k['names']) if g1 in ('pad0', 'pad1')]
  PR = [i for i, (g1, g2) in enumerate(k['names']) if g1 in ('padr0', 'padr1')]
  dist, frame, _ = M.kin(t, X); gl = dist[:, PL]; gr = dist[:, PR]; gL = gl.min(1); gR = gr.min(1)
  ks = int(np.argmin(np.maximum(gL, gR))); opp = -float(frame[ks, PL[int(gl[ks].argmin())], 0] @ frame[ks, PR[int(gr[ks].argmin())], 0])
  a = int(t.model.jnt_qposadr[t.model.joint('cubeA').id])
  print(f's{s:2d} phase-1 metric {r["true_goal"]:.4f} ({use}) | on the TRUE cube: metric {metric(t, X[-1]):.4f}, closest two-sided stage k{ks}: gL {1e3 * gL[ks]:5.1f} gR {1e3 * gR[ks]:5.1f} mm opp {opp:5.2f}, cube shift max {1e3 * np.linalg.norm(X[:, a:a + 2] - X[0, a:a + 2], axis=1).max():.1f} mm, min gaps {1e3 * gL.min():.1f}/{1e3 * gR.min():.1f}')
