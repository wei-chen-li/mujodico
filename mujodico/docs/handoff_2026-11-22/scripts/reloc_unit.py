"""Unit checks for reloc_lms.py (HANDOFF 4.A step 7) and reverse-mode through SAP."""
import os, sys, time
import numpy as np, jax, jax.numpy as jp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
import hard_tasks  # noqa
from reloc_lms import RelocLMS, B001, LMS_KW
name = sys.argv[1] if len(sys.argv) > 1 else 'FingersSphere2dRandomizedHardLong'
task = make_task(name, 0)
R = RelocLMS(task, state_bounds=False, verbose=True)
print('na', R.na, 'qa', R.qa, 'r_cap', R.r_cap, 'A (joint x contact)\n', R.A, '\nncf', R.ncf, 'contacts', len(R.contacts), [c.type.value for c in R.contacts][:3], [c.dim for c in R.contacts][:3])
N, nu = R.N, R.nu
rng = np.random.default_rng(0)
us = 0.3 * rng.standard_normal((N, nu)).clip(-3, 3)
# (c) all r = 0 rollout equals truem.rollout
truem = IppasLiftedMultipleShooting(task)
xt, _ = truem.rollout(task.x_0, us, 0.0)
X, _ = R.roll(task.x_0, us, None, 0.0, full=True)
print('(c) |roll(r=0) - truem.rollout| =', np.abs(X - xt).max())
# (b) single jump moves only the intended joint, velocities unchanged
rs = np.zeros((N, R.na)); rs[5, 1] = 0.1
X1, _ = R.roll(task.x_0, us[:6], rs[:6], 1.0, full=False)
X0, _ = R.roll(task.x_0, us[:6], None, 1.0, full=False)
d = X1[6] - X0[6]
print('(b) diff at step 6:', np.round(d, 6))
# reverse mode through SAP: 10 steps then full horizon
for n in (10, N):
  t = time.perf_counter(); G = R.grad_r(task.x_0, us[:n] if n < N else us, None, 1.0) if n == N else None
  if n < N:
    import jax
    G = np.asarray(jax.grad(lambda r: R._J(r, jp.asarray(task.x_0), jp.asarray(us), R.eps(1.0), R.params))(jp.zeros((N, R.na))))
  print(f'grad n={n}: shape {G.shape} finite {np.isfinite(G).all()} max {np.abs(G).max():.3g} t {time.perf_counter()-t:.1f}s')
# finite-difference check of one entry
t0, j0 = 20, 0
e = 1e-5; rp = np.zeros((N, R.na)); rp[t0, j0] = e
fd = (R.J(task.x_0, us, rp, 1.0) - R.J(task.x_0, us, -rp, 1.0)) / (2 * e)
print('FD check', fd, G[t0, j0])
# (a) r_cap = 0 vs LMS, one discovery phase from held init (state_bounds=False on both)
lms = R.lms
x = np.tile(np.asarray(task.x_0), (N + 1, 1))
w = np.zeros((N, lms.transcription.nw))
t = time.perf_counter()
S1 = lms.solver.solve(lms._params(B001[0]), x, w, max_iter=30)
t1 = time.perf_counter() - t
t = time.perf_counter()
S2 = R.solver.solve(R.prm(rho=0.0, smoothing=1.0, r_scale=0.0, mu_init=1e-3, mu_min=1e-2, reg=0.0), x, np.concatenate([w, np.zeros((N, R.na))], 1), max_iter=30)
t2 = time.perf_counter() - t
print('(a) LMS it', int(S1.it), 'status', int(S1.status), 'reloc it', int(S2.it), 'status', int(S2.status), 'time', round(t1, 1), round(t2, 1))
print('    |x diff| =', np.abs(np.asarray(S1.cur.x) - np.asarray(S2.cur.x)).max(), '|u diff|', np.abs(np.asarray(S1.cur.w)[:, :nu] - np.asarray(S2.cur.w)[:, :nu]).max(), 'max|r|', np.abs(np.asarray(S2.cur.w)[:, -R.na:]).max())
