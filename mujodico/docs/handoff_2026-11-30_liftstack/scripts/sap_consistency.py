"""E0-b side check: at the launch states, is the SAP solve converged?  Compares
  (a) mjx.step's own velocity update for cube A (SAP's velocity iterate, momentum-consistent by construction), and
  (b) the cube A velocity implied by the law forces at that iterate (sum of contact forces on A + gravity, dt / m) =
      what the judge's rollout applies (transcription true_step = forward -> efc_force -> _step_given_efc_force),
over solver iterations / tolerance / line-search iterations.  If (a) != (b) the force is not the momentum-consistent
impulse; the launch is then a property of the stopped iterate.
usage: sap_consistency.py [out.txt]
"""
import os, sys, time
H = 'mujodico/docs'
for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
           'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
           'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts', 'handoff_2026-11-29_local/scripts',
           'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-30_liftstack/scripts'):
  sys.path.insert(0, os.path.join(H, dd))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np, mujoco, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks  # noqa
import simtools
from mujodico import mjx
import tgate_patch
ARMS = (sys.argv[2] if len(sys.argv) > 2 else 'base').split(',')
P = 'mujodico/docs/handoff_2026-11-29_pace/results'
EVENTS = [
  ('E2K3A s1 k54', f'{P}/cpu/plans/E2K3A_GripperBlockE2D30G3Y0H_1.npz', 'GripperBlockE2D30G3Y0H', 1, 54),
  ('E2K3L s14 k76', f'{P}/cpu/plans/E2K3L_GripperBlockE2D30G3Y0H_14.npz', 'GripperBlockE2D30G3Y0H', 14, 76),
  ('E1K3A s4 k75', f'{P}/cpu/plans/E1K3A_GripperBlockE1D30G3Y0H_4.npz', 'GripperBlockE1D30G3Y0H', 4, 75),
  ('BF2A s0 k132 (dt 0.025)', f'{P}/fine/plans/BF2A_GripperBlockD30G3Y0F2H_0.npz', 'GripperBlockD30G3Y0F2H', 0, 132),
]
OUT = sys.argv[1] if len(sys.argv) > 1 else None
SETTINGS = [(None, None, None), (200, 1e-12, None), (1000, 1e-14, 50), (5000, 1e-16, 100)]
lines = []
def say(s=''):
  print(s, flush=True); lines.append(s)

say(f'SAP consistency at launch states  {time.strftime("%Y-%m-%d %H:%M")}')
for lab, f, task, seed, k in EVENTS:
  t = T.TASKS[task](seed); m0 = t.model
  us = np.load(f)['us']; simtools._TRUE.clear()
  X = np.asarray(simtools.sim_true(t, us)); xk = X[k]; u = us[k]
  va = m0.nq + int(m0.jnt_dofadr[m0.joint('cubeA').id])
  say(f'\n== {lab}: judge rollout k+1 cube A velocity {np.round(X[k+1, va:va+3], 3)} ({np.linalg.norm(X[k+1, va:va+3]):.2f} m/s)')
  for arm in ARMS:
   tgate_patch.disable()
   if arm.startswith('tgate'): tgate_patch.enable(float(arm.split('_')[1]) * 1e-3)
   say(f'  arm {arm}')
   for it, tol, ls in SETTINGS:
    m = T.TASKS[task](seed).model
    if arm == 'ellip': m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    if it: m.opt.iterations = it
    if tol: m.opt.tolerance = tol
    if ls: m.opt.ls_iterations = ls
    mx = mjx.put_model(m, impl='jax', contact_approximation=t.contact_approx, contact_smoothing=0.0)
    A = m.body('cubeA').id; mass = float(m.body_mass[A]); dt = float(m.opt.timestep)
    d0 = mjx.make_data(mx, impl=mx.impl).replace(qpos=jp.asarray(xk[:m.nq]), qvel=jp.asarray(xk[m.nq:m.nq + m.nv]), ctrl=jp.asarray(u))
    d = jax.jit(lambda d: mjx.step(mx, d))(d0)
    va_step = np.asarray(d.qvel)[va - m.nq:va - m.nq + 3]
    # force-implied: qfrc_constraint restricted to A's linear dofs (world frame for a free joint)
    df = jax.jit(lambda d: mjx.forward(mx, d))(d0)
    qc = np.asarray(df.qfrc_constraint)[va - m.nq:va - m.nq + 3]
    v_impl = xk[va:va + 3] + dt * (qc + mass * np.asarray(m.opt.gravity)) / mass
    say(f'   iterations {m.opt.iterations:5d} tol {m.opt.tolerance:.0e} ls {m.opt.ls_iterations:3d} | mjx.step v_A {np.round(va_step, 3)} '
        f'| law-force-implied v_A {np.round(v_impl, 3)} ({np.linalg.norm(v_impl):.2f} m/s)')
if OUT:
  open(OUT, 'w').write('\n'.join(lines) + '\n')
