"""Replay a plan under the smoothed planning law (LMS_KW, as PLF-V) at several smoothing multipliers and under the
true law; per law print the cube height trace (every 2nd step) and the terminal metric.
usage: diag_model_vs_true.py <Task> <seed> <plan.npz>"""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax
jax.config.update('jax_enable_x64', True)
import bench_tasks as T
from reloc_lms import LMS_KW
from simtools import sim_true, metric
from mujodico.examples.methods import IppasLiftedMultipleShooting
name, seed, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
t = T.TASKS[name](seed); m = t.model; us = np.load(path)['us']
qa = m.jnt_qposadr[m.joint('cubeA').id]
lms = IppasLiftedMultipleShooting(t, **LMS_KW)
def show(tag, X):
  print(f"{tag:12s} metric {metric(t, X[-1]):.4f}  dz: " + ' '.join(f"{(X[k, qa+2]-X[0, qa+2])*100:+4.1f}" for k in range(0, len(X), 2)))
for s in (1.0, 0.1, 0.01, 1e-3):
  X, _ = lms.rollout(t.x_0, us, s); show(f'plan sig {s:g}', X)
show('TRUE', sim_true(t, us))
