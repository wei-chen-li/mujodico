"""Jacobian of true_step, unpatched vs patched, at smoothing 0 and 0.01 (LF1 s44, k40 and k10), + FD check where finite."""
import sys
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts')
from e0common import *  # noqa
import truestep_patch
from mujodico.examples.methods import IppasLiftedMultipleShooting
D = 'mujodico/docs/handoff_2026-11-29_pace/results'
t = T.TASKS['GripperCubeLift'](44); us = np.load(f'{D}/fine/plans/LF1_GripperCubeLift_44.npz')['us']
for patched in (False, True):
  (truestep_patch.enable if patched else truestep_patch.disable)()
  with jax.default_device(CPU):
    tm = IppasLiftedMultipleShooting(t); ts = tm.transcription.true_step
    X, _ = tm.rollout(t.x_0, us, 0.0)
    for k in (10, 40):
      for eps in (0.0, 0.01):
        x, u = jp.asarray(X[k]), jp.asarray(us[k])
        f = jax.jit(lambda x_, u_: ts(x_, u_, jp.asarray(eps))[0])
        Jx, Ju = (np.asarray(a) for a in jax.jacfwd(f, argnums=(0, 1))(x, u))
        msg = f'finite x {np.isfinite(Jx).all()} u {np.isfinite(Ju).all()}'
        if np.isfinite(Ju).all():
          e = []
          for j in range(0, us.shape[1], 2):
            h = 1e-6; du = np.zeros(u.size); du[j] = h
            fd = (np.asarray(f(x, u + du)) - np.asarray(f(x, u - du))) / (2 * h)
            e.append(np.max(np.abs(fd - Ju[:, j])) / max(1e-3, np.max(np.abs(fd))))
          msg += f'  FD rel err (u cols) max {max(e):.2e}'
        print(f'patched {patched}  k{k} eps {eps}: {msg}', flush=True)
