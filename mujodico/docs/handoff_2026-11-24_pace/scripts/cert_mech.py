"""Certify the capsule-mechanism variants: witness true metric (seeds 0-2), zero-control rest drift/tilt, contact count."""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, witnesses as W
from simtools import sim_true, metric
from mujodico import mjx
names = sys.argv[1:] or ['GripperCubeLift', 'GripperCapsuleLift', 'GripperTallBoxLift', 'GripperCubeRaisedLift', 'GripperCubeNarrowLift', 'GripperCapsuleLiftWide']
for name in names:
  for s in range(3):
    t = T.TASKS[name](s); m = t.model; a = m.jnt_qposadr[m.joint('cubeA').id]
    X = sim_true(t, W.WITNESS[name](t)); r = metric(t, X[-1])
    X0 = sim_true(t, np.zeros((t.horizon, t.nu)))
    drift = np.linalg.norm(X0[-1, a:a + 3] - X0[0, a:a + 3]); tilt = 2 * np.degrees(np.arccos(min(1, abs(X0[-1, a + 3]))))
    ncon = mjx.make_data(mjx.put_model(m, impl='jax'), impl='jax')._impl.ncon if s == 0 else ''
    print(f'{name:24s} s{s}: witness {r:.4f} {"OK" if r < 0.01 else "FAIL"} | rest drift {drift*1e3:.2f} mm tilt {tilt:.2f} deg | ncon {ncon}', flush=True)
