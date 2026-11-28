"""E-B0 unit checks + witness certification for object viscosity (HANDOFF_model_homotopy.md 5.2).
usage: JAX_PLATFORMS=cpu IPPAS_EXPORT='' python test_visc.py"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, witnesses as W
from simtools import sim_true, metric
from reloc_lms import LMS_KW
from mujodico.examples.methods import IppasLiftedMultipleShooting

# 1. free-flight velocity ratio per step = 1 / (1 + beta) (horizontal and angular; vertical has gravity)
for tag, beta in (('03', 0.3), ('1', 1.0), ('3', 3.0)):
  t = T.TASKS['GripperCubeLiftVisc' + tag](0); m = t.model
  a = m.jnt_qposadr[m.joint('cubeA').id]; va = m.nq + m.jnt_dofadr[m.joint('cubeA').id]
  x0 = t.x_0.copy(); x0[a + 2] += 0.3; x0[va:va + 6] = [0.5, -0.3, 0.0, 2.0, -1.0, 0.5]
  X = sim_true(t, np.zeros((3, t.nu)), x0=x0)
  rl = X[1, va:va + 2] / X[0, va:va + 2]; ra = X[1, va + 3:va + 6] / X[0, va + 3:va + 6]
  vz_pred = (X[0, va + 2] - 9.81 * m.opt.timestep) / (1 + beta)
  print(f'Visc{tag}: lin ratio {rl.round(5)} ang ratio {ra.round(5)} expected {1 / (1 + beta):.5f}; vz {X[1, va + 2]:.5f} pred {vz_pred:.5f}', flush=True)

# 2. lifted == true_step along the witness (planning transcription of the viscous task variant)
for tag in ('1',):
  t = T.TASKS['GripperCubeLiftVisc' + tag](0)
  lms = IppasLiftedMultipleShooting(t, **LMS_KW); tr = lms.transcription; us = W.WITNESS['GripperCubeLift'](t)
  Xs, _ = lms.rollout(t.x_0, us, 1e-3); eps = jp.asarray(tr.contact_smoothing * 1e-3); nu = t.nu
  def both(x, u):
    cf = -tr.stage_equality(x, jp.concatenate([u, jp.zeros(tr.nw - nu)]), None, eps)
    return tr.dynamics(x, jp.concatenate([u, cf])), tr.true_step(x, u, eps)[0]
  a1, a2 = jax.jit(jax.vmap(both))(jp.asarray(Xs[:-1]), jp.asarray(us))
  print(f'Visc{tag}: max|lifted - true_step| along witness {float(jp.max(jp.abs(a1 - a2))):.3g}', flush=True)

# 3. witness certification + zero-control rest drift (as cert_variants.py)
for tag in ('03', '1', '3'):
  name = 'GripperCubeLiftVisc' + tag
  for s in range(3):
    t = T.TASKS[name](s); m = t.model; a = m.jnt_qposadr[m.joint('cubeA').id]
    X = sim_true(t, W.WITNESS[name](t)); r = metric(t, X[-1])
    X0 = sim_true(t, np.zeros((t.horizon, t.nu)))
    drift = np.linalg.norm(X0[-1, a:a + 3] - X0[0, a:a + 3])
    print(f'{name:22s} s{s}: witness metric {r:.4f} {"OK" if r < 0.01 else "FAIL"} | zero-control drift {drift * 1e3:.2f} mm', flush=True)

# 4. planning-only patch: VISC_BETA 1, VISC_BETAJ 0 -> judge rollout unchanged, planning model damped
t = T.TASKS['GripperCubeLift'](0); us = W.WITNESS['GripperCubeLift'](t)
Xj0 = IppasLiftedMultipleShooting(t).rollout(t.x_0, us, 0.0)[0]
os.environ['VISC_BETA'] = '1'; os.environ['VISC_BETAJ'] = '0'
import visc_patch; visc_patch.apply()
Xj1 = IppasLiftedMultipleShooting(t).rollout(t.x_0, us, 0.0)[0]
print(f'planning-only patch: judge max|diff| {np.abs(Xj1 - Xj0).max():.3g} (must be 0)', flush=True)
m = t.model; a = m.jnt_qposadr[m.joint('cubeA').id]; va = m.nq + m.jnt_dofadr[m.joint('cubeA').id]
x0 = t.x_0.copy(); x0[a + 2] += 0.3; x0[va:va + 6] = [0.5, -0.3, 0.0, 2.0, -1.0, 0.5]
Xp = IppasLiftedMultipleShooting(t, **LMS_KW).rollout(x0, np.zeros((3, t.nu)), 1e-3)[0]
print(f'planning-only patch: planning model lin ratio {(Xp[1, va:va + 2] / Xp[0, va:va + 2]).round(5)} (expect 0.5)', flush=True)
Xw = IppasLiftedMultipleShooting(t, **LMS_KW).rollout(t.x_0, us, 1e-3)[0]
print(f'planning-only patch: witness in the viscous planning model (mult 1e-3) metric {metric(t, Xw[-1]):.4f}', flush=True)
