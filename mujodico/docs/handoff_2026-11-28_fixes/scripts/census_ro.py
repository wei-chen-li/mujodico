"""First-exploration census (2026-11-28 fixes): true-law rollout of the hand-off controls (last 'ip' record's Uro) of each
STOP_FIRST dump, classified with classify.py.  usage (repo root): census_ro.py <dump dir> <label> <task> <a:b>"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import numpy as np
import mechlib as M
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-27_diag', 'scripts'))
import diag_tasks  # noqa
sys.path.insert(0, HERE)
import fix_tasks  # noqa
from classify import classify
T = M.T
d, lab, task, rng = sys.argv[1:5]; a_, b_ = map(int, rng.split(':'))
cnt = {}
for s in range(a_, b_):
  f = os.path.join(d, f'{lab}_{s}.pkl')
  if not os.path.exists(f):
    continue
  recs = pickle.load(open(f, 'rb')); first = []
  for rec in recs:
    if rec['kind'] != 'ip' or (first and rec['it'] < first[-1]['it']):
      break
    first.append(rec)
  t = T.TASKS[task](s); U = np.asarray(first[-1]['Uro'])[:, :t.nu]
  r = classify(t, U); cnt[r['cls']] = cnt.get(r['cls'], 0) + 1
  print(f"{lab} s{s}: it {int(first[-1]['it'])} {r['cls']:16s} metric {r['mT']:.3f} | held {r['n_held']} held+air {r['n_held_air']} | lift {r['lift']:.0f} mm push {r['push']:.0f} mm", flush=True)
print(f'== {lab}: ' + ', '.join(f'{k} {v}' for k, v in sorted(cnt.items())))
