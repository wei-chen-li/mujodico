"""Closed-loop robustness of stored plans: TVLQR around the plan (true law at the planning dt, jax jacobians, task Q / R, small
state regularization), executed at dt / n with u = u_k + K_k (x(t_k) - x_k) held for n fine steps.  Reports open-loop and
closed-loop held task metric (object-only, last 6 coarse-grid states) at dt / n.
usage: closed_loop.py <plans dir> <n> LABEL:TASK:SEED ..."""
import os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
          'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, tool_tasks
from simtools import sim_true, metric
from mujodico.examples.methods import IppasLiftedMultipleShooting
import robust_table as RT

P, n = sys.argv[1], int(sys.argv[2])
cpu = jax.devices('cpu')[0]


def held(t, X, K=5):
  return max(metric(t, x) for x in X[-K - 1:])


for spec in sys.argv[3:]:
  lab, task, s = spec.split(':'); s = int(s)
  t = T.TASKS[task](s); tf = RT.fine(T.TASKS[task], n)(s); m = t.model
  us = np.load(os.path.join(P, f'{lab}_{task}_{s}.npz'))['us']
  with jax.default_device(cpu):
    tm = IppasLiftedMultipleShooting(t); tm.rollout(t.x_0, np.zeros_like(us), 0.0)
    step = tm.transcription.true_step
    fm = IppasLiftedMultipleShooting(tf); fm.rollout(tf.x_0, np.zeros((tf.horizon, tf.nu)), 0.0)
    fstep = jax.jit(lambda x, u: fm.transcription.true_step(x, u, jp.asarray(0.0))[0])
    f = lambda x, u: step(x, u, jp.asarray(0.0))[0]
    jac = jax.jit(jax.jacfwd(f, argnums=(0, 1)))
    X = np.asarray(sim_true(t, us)); N = len(us); nx = X.shape[1]
    Q = np.asarray(t.Q) + 1e-3 * np.eye(nx); Qf = np.asarray(t.Qf) + 1e-2 * np.eye(nx); R = np.asarray(t.R) + 1e-4 * np.eye(t.nu)
    AB = [jac(jp.asarray(X[k]), jp.asarray(us[k])) for k in range(N)]
    Pm = Qf; Ks = [None] * N
    for k in reversed(range(N)):
      A, B = (np.asarray(v) for v in AB[k])
      if not (np.isfinite(A).all() and np.isfinite(B).all()):
        A = np.nan_to_num(A); B = np.nan_to_num(B)
      Kk = -np.linalg.solve(R + B.T @ Pm @ B, B.T @ Pm @ A)
      Pm = Q + A.T @ Pm @ (A + B @ Kk); Pm = 0.5 * (Pm + Pm.T); Ks[k] = Kk
    lo, hi = np.asarray(m.actuator_ctrlrange[:, 0]), np.asarray(m.actuator_ctrlrange[:, 1])
    off = np.asarray(getattr(t, 'u_offset', np.zeros(t.nu)))
    x = jp.asarray(t.x_0); Xc = [np.asarray(x)]
    for k in range(N):
      u = np.clip(us[k] + Ks[k] @ (np.asarray(x) - X[k]), lo - off, hi - off)
      for _ in range(n):
        x = fstep(x, jp.asarray(u))
      Xc.append(np.asarray(x))
    Xc = np.array(Xc)
    Xo = np.asarray(sim_true(tf, np.repeat(us, n, 0)))[::n]
  print(f'{lab} {task} s{s}: coarse held {held(t, X):.4f} | dt/{n} open-loop held {held(t, Xo):.4f} | dt/{n} CLOSED-LOOP held {held(t, Xc):.4f} (final {metric(t, Xc[-1]):.4f})', flush=True)
