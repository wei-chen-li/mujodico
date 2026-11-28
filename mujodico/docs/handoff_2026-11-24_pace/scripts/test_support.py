"""support_patch checks: judge bit-identical, planning model changed (inertia / narrow-feet support), witness in the planning model."""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
import numpy as np, jax; jax.config.update('jax_enable_x64', True)
import bench_tasks as T, witnesses as W
from simtools import metric
from reloc_lms import LMS_KW
from mujodico.examples.methods import IppasLiftedMultipleShooting
t = T.TASKS['GripperCubeLift'](0); us = W.WITNESS['GripperCubeLift'](t)
J0 = IppasLiftedMultipleShooting(t).rollout(t.x_0, us, 0.0)[0]; P0 = IppasLiftedMultipleShooting(t, **LMS_KW).rollout(t.x_0, us, 1e-3)[0]
import support_patch; support_patch.apply()
J1 = IppasLiftedMultipleShooting(t).rollout(t.x_0, us, 0.0)[0]; P1 = IppasLiftedMultipleShooting(t, **LMS_KW).rollout(t.x_0, us, 1e-3)[0]
print('judge max|diff|', float(np.abs(J1 - J0).max()), '| planning max|diff|', float(np.abs(P1 - P0).max()), '| witness metric planning model', round(metric(t, P1[-1]), 5), 'judge', round(metric(t, J1[-1]), 5))
m = t.model; a = m.jnt_qposadr[m.joint('cubeA').id]
Z = IppasLiftedMultipleShooting(t, **LMS_KW).rollout(t.x_0, np.zeros((t.horizon, t.nu)), 1e-3)[0]
print('planning model rest drift (mm)', round(float(np.linalg.norm(Z[-1, a:a + 3] - Z[0, a:a + 3])) * 1e3, 2))
