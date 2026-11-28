"""Copy a node-local queue's plans (label filter) to a /storage dir, writing <label>_<Task>_<seed>.npz (incumbent, us) and
<label>work_<Task>_<seed>.npz (us = the phase-1 working plan us_work) for --from-us hand-offs.
usage: python export_plans.py <out_dir> <label-prefix> <RESDIR> [<RESDIR> ...]"""
import sys, os, glob, numpy as np
out, pre = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
for D in sys.argv[3:]:
  for p in glob.glob(os.path.join(D, 'plans', pre + '*.npz')):
    P = np.load(p); b = os.path.basename(p); lab, rest = b.split('_', 1)
    np.savez(os.path.join(out, b), us=P['us'])
    if 'us_work' in P:
      np.savez(os.path.join(out, f'{lab}work_{rest}'), us=P['us_work'])
    print(b)
