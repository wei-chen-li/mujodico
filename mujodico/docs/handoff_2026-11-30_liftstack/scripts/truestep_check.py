"""E1-style checks of truestep_patch (TRUE_STEP=sap):
 (a) LF1 lift plans (no readout jumps): patched judge rollout == unpatched to ~1e-6 (max |dx| over the trajectory)
 (b) launch events: patched judge step from the launch state gives SAP's velocity (no launch); recorded speed for reference
 (c) Jacobian of the patched true_step at a contact state is finite (jacfwd), and FD agrees on a few columns"""
import sys
sys.path.insert(0, 'mujodico/docs/handoff_2026-11-30_liftstack/scripts')
from e0common import *  # noqa
import simtools, truestep_patch
D = 'mujodico/docs/handoff_2026-11-29_pace/results'
def roll(task, us, x0=None, patched=False):
  (truestep_patch.enable if patched else truestep_patch.disable)(); simtools._TRUE.clear()
  return np.asarray(simtools.sim_true(task, us, x0=x0))
print('(a) LF1: max |dx| patched vs unpatched judge rollout', flush=True)
for s in (41, 44, 47, 51, 57):
  t = T.TASKS['GripperCubeLift'](s); us = np.load(f'{D}/fine/plans/LF1_GripperCubeLift_{s}.npz')['us']
  Xa, Xb = roll(t, us), roll(t, us, patched=True)
  print(f'   s{s}: {np.max(np.abs(Xa - Xb)):.2e}   metric {simtools.metric(t, Xa[-1]):.4f} -> {simtools.metric(t, Xb[-1]):.4f}', flush=True)
print('(b) launch events: cube A speed after the step, unpatched -> patched', flush=True)
for lab, f, task, s, k in [('E2K3A s1 k54', f'{D}/cpu/plans/E2K3A_GripperBlockE2D30G3Y0H_1.npz', 'GripperBlockE2D30G3Y0H', 1, 54),
                           ('E1K3A s4 k75', f'{D}/cpu/plans/E1K3A_GripperBlockE1D30G3Y0H_4.npz', 'GripperBlockE1D30G3Y0H', 4, 75),
                           ('BF2A s0 k132', f'{D}/fine/plans/BF2A_GripperBlockD30G3Y0F2H_0.npz', 'GripperBlockD30G3Y0F2H', 0, 132)]:
  t = T.TASKS[task](s); m = t.model; us = np.load(f)['us']; va = m.nq + int(m.jnt_dofadr[m.joint('cubeA').id])
  X = roll(t, us); a = X[k + 1, va:va + 3]; b = roll(t, us[k:k + 1], x0=X[k], patched=True)[1, va:va + 3]
  Xp = roll(t, us, patched=True); vmax = np.max(np.linalg.norm(Xp[:, va:va + 3], axis=1)); vmax0 = np.max(np.linalg.norm(X[:, va:va + 3], axis=1))
  print(f'   {lab}: {np.linalg.norm(a):.2f} -> {np.linalg.norm(b):.3f} m/s;  whole plan peak cube speed {vmax0:.2f} -> {vmax:.2f};  '
        f'final metric {simtools.metric(t, X[-1]):.3f} -> {simtools.metric(t, Xp[-1]):.3f}', flush=True)
print('(c) Jacobian of the patched true_step', flush=True)
truestep_patch.enable()
from mujodico.examples.methods import IppasLiftedMultipleShooting
t = T.TASKS['GripperCubeLift'](44); us = np.load(f'{D}/fine/plans/LF1_GripperCubeLift_44.npz')['us']
with jax.default_device(CPU):
  tm = IppasLiftedMultipleShooting(t); ts = tm.transcription.true_step
  X, _ = tm.rollout(t.x_0, us, 0.0); x, u = jp.asarray(X[40]), jp.asarray(us[40])
  f = jax.jit(lambda x_: ts(x_, u, jp.asarray(0.0))[0])
  Jx = np.asarray(jax.jacfwd(f)(x))
  e = []
  for j in (0, 3, 10, t.model.nq + 2):
    h = 1e-6; dx = np.zeros(x.size); dx[j] = h
    fd = (np.asarray(f(x + dx)) - np.asarray(f(x - dx))) / (2 * h)
    e.append(np.max(np.abs(fd - Jx[:, j])) / max(1.0, np.max(np.abs(fd))))
  print(f'   jacfwd finite: {np.isfinite(Jx).all()}, max |J| {np.max(np.abs(Jx)):.3g}; FD rel. error on 4 columns {np.round(e, 4)}', flush=True)
