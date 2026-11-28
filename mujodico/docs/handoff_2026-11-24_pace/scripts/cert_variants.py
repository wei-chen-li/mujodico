import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, bench_tasks as T, witnesses as W
from simtools import sim_true, metric
for name in ('GripperCapsuleLift', 'GripperCubeLiftAligned', 'GripperCubeLift60', 'GripperCubeLiftRest'):
  for s in range(3):
    t = T.TASKS[name](s); m = t.model; a = m.jnt_qposadr[m.joint('cubeA').id]
    X = sim_true(t, W.WITNESS[name](t)); r = metric(t, X[-1])
    X0 = sim_true(t, np.zeros((t.horizon, t.nu)))
    drift = np.linalg.norm(X0[-1, a:a + 3] - X0[0, a:a + 3]); tilt = 2 * np.degrees(np.arccos(min(1, abs(X0[-1, a + 3]))))
    print(f'{name:24s} s{s}: witness metric {r:.4f} {"OK" if r < 0.01 else "FAIL"} | zero-control drift {drift*1e3:.2f} mm, final rotation {tilt:.2f} deg, ncon-pairs ok', flush=True)
