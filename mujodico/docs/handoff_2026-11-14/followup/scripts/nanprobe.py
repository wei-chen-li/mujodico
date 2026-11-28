"""Locate the first non-finite step of a dumped true-law rollout and inspect it."""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wvcp
from wvcp import make_task, true_roll
task = make_task('FingerCircularKnob', 0)
m = task.model
print('nq', m.nq, 'nv', m.nv, 'nu', m.nu, 'dt', m.opt.timestep, 'ctrlrange', m.actuator_ctrlrange.tolist())
for f in sorted(glob.glob(sys.argv[1])):
  d = np.load(f); x0, us = d['x0'], d['us']
  rs = [true_roll(task, x0, us) for _ in range(2)]
  xs, cfs = rs[0]
  bad = ~np.isfinite(xs).all(1); k = int(np.argmax(bad)) if bad.any() else -1
  same = np.array_equal(np.nan_to_num(rs[0][0], nan=7.7), np.nan_to_num(rs[1][0], nan=7.7))
  print(os.path.basename(f), 'first_nonfinite_state', k, 'of', len(xs), 'repeat_identical', same,
        'us_absmax', float(np.abs(us).max()), 'us_finite', bool(np.isfinite(us).all()))
  if k > 0:
    for j in range(max(0, k - 4), k + 1):
      x = xs[j]
      print(f'  step {j}: |q|max {np.abs(x[:m.nq]).max():.3g} |v|max {np.abs(x[m.nq:]).max():.3g}',
            'cf|max', f'{np.abs(cfs[j]).max():.3g}' if j < len(cfs) else '-', 'u', np.round(us[min(j, len(us)-1)], 3))
    np.save(f.replace('.npz', '_pre.npy'), np.concatenate([xs[k - 1], us[k - 1]]))
