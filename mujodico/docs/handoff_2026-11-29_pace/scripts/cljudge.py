"""Closed-loop robustness of stored plans (2026-11-30): TVLQR on the true law linearised along the plan's coarse (dt) trajectory,
executed at dt/n (contact-consistent fine task, solref tc floored at 2 dt; control held over the n substeps):
u_k = clip(ubar_k - K_k (x(t_k) - xbar_k)).  Reports the metric (final state, or max over the last HELD_K+1 states) open-loop at dt,
open-loop at dt/n, closed-loop at dt/n.
usage: cljudge.py <plans dir> <n> <label>:<Task>:<seeds,comma> ...   env: HELD_K (0), CL_EPS (linearisation smoothing mult, 0),
CL_QS (state weight scale, 1), CL_R (control weight, 1e-2 x (range)^-2 ... see code)"""
import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import jax, jax.numpy as jp, pace_tasks, simtools
from mujodico.examples.methods import IppasLiftedMultipleShooting
D, n = sys.argv[1], int(sys.argv[2]); K = int(os.environ.get('HELD_K', '0'))
EPS = float(os.environ.get('CL_EPS', '0')); QS = float(os.environ.get('CL_QS', '1')); RW = float(os.environ.get('CL_R', '1'))
cpu = jax.devices('cpu')[0]
_lin = {}
def lin(tc):
  key = type(tc).__name__
  if key not in _lin:
    with jax.default_device(cpu):
      tm = IppasLiftedMultipleShooting(tc); st = tm.transcription.true_step
      eps = float(tm.transcription.contact_smoothing) * EPS
      f = lambda x, u: st(x, u, eps)[0]
      _lin[key] = jax.jit(jax.vmap(jax.jacfwd(f, argnums=(0, 1))))
  return _lin[key]
for spec in sys.argv[3:]:
  lab, task, seeds = spec.split(':')
  fname = task + f'F{n}T'
  if fname not in T.TASKS: pace_tasks.fine_tc(task, n)
  res = []
  for s in map(int, seeds.split(',')):
    f = os.path.join(D, f'{lab}_{task}_{s}.npz')
    if not os.path.exists(f): continue
    us = np.load(f)['us']; tc = T.TASKS[task](s); tf = T.TASKS[fname](s)
    met = lambda X: max(simtools.metric(tc, x) for x in X[-K - 1:])
    Xc = np.asarray(sim_true(tc, us)); N = len(us)
    with jax.default_device(cpu):
      A, B = lin(tc)(jp.asarray(Xc[:-1]), jp.asarray(us))
    A, B = np.asarray(A), np.asarray(B)
    Qd = QS * (np.diag(np.asarray(tc.metric_Q)) + 1e-2); Q = np.diag(Qd)
    lb, ub = [np.asarray(b, float) for b in tc.u_bounds]; R = RW * np.diag(1e-2 / np.maximum(ub - lb, 1e-3) ** 2)
    P = Q.copy(); Ks = [None] * N
    for k in reversed(range(N)):
      a, b = A[k], B[k]
      if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))): a = np.nan_to_num(a); b = np.nan_to_num(b)
      Kk = np.linalg.solve(R + b.T @ P @ b, b.T @ P @ a); Ks[k] = Kk
      P = Q + a.T @ P @ (a - b @ Kk); P = 0.5 * (P + P.T)
    if os.environ.get("CL_DBG"): print("  dbg |A|", np.abs(A).max(), "nanA", np.isnan(A).sum(), "|B|", np.abs(B).max(), "nanB", np.isnan(B).sum(), "|K|", max(np.abs(k_).max() for k_ in Ks), flush=True)
    x = np.asarray(tc.x_0, float); Xcl = [x]
    for k in range(N):
      u = np.clip(us[k] - Ks[k] @ (x - Xc[k]), lb, ub)
      Xs = np.asarray(sim_true(tf, np.repeat(u[None], n, 0), x0=x)); x = Xs[-1]; Xcl.append(x)
    Xcl = np.array(Xcl); Xo = np.asarray(sim_true(tf, np.repeat(us, n, 0)))[::n]
    r = (met(Xc), met(Xo), met(Xcl)); res.append((s,) + r)
    print(f'  {lab} s{s}: open@dt {r[0]:.4f} | open@dt/{n} {r[1]:.4f} | closed@dt/{n} {r[2]:.4f}', flush=True)
  ok = [x for x in res if x[1] < 0.01]
  print(f'{lab} ({task}): solved@dt {len(ok)}/{len(res)}, open-loop robust {sum(x[2] < 0.01 for x in ok)}, CLOSED-LOOP robust '
        f'{sum(x[3] < 0.01 for x in ok)}', flush=True)
