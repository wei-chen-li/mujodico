"""Servo slack (command - actual, per actuator group) along a plan, true law.  Prints per 10-step window: wrist xyz slack (mm), wrist rot slack (deg),
finger/jaw slack (rad or mm, max abs), contact counts."""
import os, sys
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, R + '/handoff_2026-11-25_mech/scripts')
import numpy as np
import mechlib as M
sys.path.insert(0, R + '/handoff_2026-11-27_diag/scripts'); import diag_tasks  # noqa
sys.path.insert(0, R + '/handoff_2026-11-28_fixes/scripts'); import fix_tasks  # noqa
from simtools import sim_true
T = M.T
d, lab, task, seeds = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(',')]
for s in seeds:
  t = T.TASKS[task](s); m = t.model; off = t.u_offset
  us = np.load(os.path.join(d, f'{lab}_{task}_{s}.npz'))['us']; X = sim_true(t, us); N = len(us)
  jq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
  sl = (us + off) - X[1:, jq]            # command - achieved position, per actuator
  kp = m.actuator_gainprm[:, 0]
  F = sl * kp
  print(f'== {lab} {task} s{s}: per 10-step window  wrist slack xyz mm | wrist force N (z) | hand/jaw max |slack|')
  for k in range(0, N, 10):
    w = slice(k, min(N, k + 10))
    print(f'  k {k:2d}-{min(N,k+10)-1:2d}: {np.round(1e3*sl[w,:3].mean(0)).astype(int)} | Fz {F[w,2].mean():6.1f} | hand {np.abs(sl[w,6:]).max():.3f}')
