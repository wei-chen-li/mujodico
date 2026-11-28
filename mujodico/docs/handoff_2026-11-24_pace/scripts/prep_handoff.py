"""Phase-2 start plans (HANDOFF_model_homotopy.md 4.3): for every phase-1 row of the given labels, write
<out>/<label>_<Task>_<seed>.npz with us = the incumbent if phase 1 solved (row true_ok), else the working plan (us_work).
Also copies the incumbent as <label>inc_... and the round-0 plan (us_r0, if present) for offline analysis.
usage: prep_handoff.py <out_dir> <label,...> <RESDIR> [<RESDIR> ...]   (rows: every *.jsonl in RESDIR; plans: RESDIR/plans)"""
import os, sys, glob, json
import numpy as np
out, labs = sys.argv[1], sys.argv[2].split(','); os.makedirs(out, exist_ok=True)
for D in sys.argv[3:]:
  rows = {}
  for f in glob.glob(os.path.join(D, '*.jsonl')):
    if os.path.basename(f).startswith('queue'): continue
    for l in open(f):
      if l.startswith('{'):
        r = json.loads(l); rows[(r['label'], r['task'], r['seed'])] = r
  for (lab, task, s), r in rows.items():
    if lab not in labs: continue
    p = os.path.join(D, 'plans', f'{lab}_{task}_{s}.npz')
    if not os.path.exists(p): print('missing plan', p); continue
    P = np.load(p)
    us = P['us'] if r['true_ok'] or 'us_work' not in P.files else P['us_work']
    np.savez(os.path.join(out, f'{lab}_{task}_{s}.npz'), us=us)
    np.savez(os.path.join(out, f'{lab}inc_{task}_{s}.npz'), us=P['us'])
    if 'us_r0' in P.files:
      np.savez(os.path.join(out, f'{lab}r0_{task}_{s}.npz'), us=P['us_r0'])
    print(lab, task, s, 'incumbent' if r['true_ok'] else 'work', round(r['true_goal'], 4))
