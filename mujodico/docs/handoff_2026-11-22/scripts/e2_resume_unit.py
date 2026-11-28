"""E2: unit checks of the resumable solve (ippas_resume.py).
(a) start(chunk_end=k+1) == solver.solve(max_iter=k)
(b) start(6) + resume(11, 16, 21) == start(21)   (x, w, y, zL, mu)
(c) the same on seeds that enter restoration (4, 6)
(d) resume(relin=True) with unchanged params: iterate after 1 step, restorations within 5
plus timings: compile, resume(5), one true rollout, one retraction.
usage: e2_resume_unit.py [seeds 0,4,6]"""
import sys, time
import numpy as np
import jax, jax.numpy as jp
H = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H + '/handoff_2026-11-22/scripts')
sys.path.insert(0, H + '/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
import hard_tasks  # noqa
from reloc_lms import LMS_KW
from ippas_resume import Resumable

seeds = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else '0,4,6').split(',')]
name = 'FingersSphere2dRandomizedHardLong'
PH = lambda sm, mi, mm: dict(smoothing=sm, iters=100, hess=[1, 0, 0], mu_init=mi, mu_min=mm)
lms = None
def diff(S1, S2):
  f = lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) if np.size(a) else 0.0
  d = dict(x=f(S1.cur.x, S2.cur.x), w=f(S1.cur.w, S2.cur.w))
  if hasattr(S2.cur, 'y'):
    d.update(y=max(f(a, b) for a, b in zip(jax.tree.leaves(S1.cur.y), jax.tree.leaves(S2.cur.y))),
             zL=max(f(a, b) for a, b in zip(jax.tree.leaves(S1.cur.zL), jax.tree.leaves(S2.cur.zL))),
             mu=f(S1.cur.mu, S2.cur.mu))
  d.update(it=(int(S1.it), int(S2.it)), resto=(int(S1.n_resto), int(S2.n_resto)))
  return d
for seed in seeds:
  task = make_task(name, seed)
  if lms is None:
    lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[PH(1, 1e-3, 1e-2)], max_iter=100, **LMS_KW)
    trans = lms.transcription; nu = task.nu; N = task.horizon; ncf = trans.nw - nu
    truem = IppasLiftedMultipleShooting(task)
    def _law_roll(x0, us, eps):
      def step(x, u):
        cf = -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)
        return trans.dynamics(x, jp.concatenate([u, cf])), (x, cf)
      xN, (X, cfs) = jax.lax.scan(step, x0, us)
      return jp.concatenate([X, xN[None]]), cfs
    law_roll = jax.jit(_law_roll)
    R = Resumable(lms.solver)
  else:
    lms.update(task); truem.update(task)
  us = np.zeros((N, nu))
  Xs, cfs = law_roll(jp.asarray(task.x_0), jp.asarray(us), jp.asarray(trans.contact_smoothing * 1.0))
  Xs = np.asarray(Xs); Ws = np.concatenate([us, np.asarray(cfs)], 1)
  prm = lms._params(PH(1, 1e-3, 1e-2))
  t0 = time.perf_counter(); S20 = R.start(prm, Xs, Ws, 21); jax.block_until_ready(S20.cur.x)
  print(f'seed {seed}: first start(21) incl. compile {time.perf_counter() - t0:.1f} s', flush=True)
  Sref = lms.solver.solve(prm, Xs, Ws, max_iter=20)
  print('  (a) start(21) vs solve(20):', diff(S20, Sref), flush=True)
  S = R.start(prm, Xs, Ws, 6)
  for ce in (11, 16, 21):
    t0 = time.perf_counter(); S = R.resume(prm, S, ce); jax.block_until_ready(S.cur.x); dtr = time.perf_counter() - t0
  print(f'  (b) start(6)+3 resume vs start(21): {diff(S, S20)}  resume(5) {dtr*1e3:.0f} ms', flush=True)
  # longer: up to 61 in chunks of 5 vs one, catches restoration on more seeds
  S61 = R.start(prm, Xs, Ws, 61); Sc = R.start(prm, Xs, Ws, 6)
  for ce in range(11, 62, 5):
    Sc = R.resume(prm, Sc, ce)
  print(f'  (c) 61 in chunks vs one: {diff(Sc, S61)} status {int(Sc.status)} {int(S61.status)}', flush=True)
  S1 = R.resume(prm, S20, 22); S1r = R.resume(prm, S20, 22, relin=True)
  S5r = R.resume(prm, S20, 26, relin=True)
  print(f'  (d) relin vs plain after 1 step: {diff(S1, S1r)}; resto within 5 after relin: {int(S5r.n_resto) - int(S20.n_resto)}', flush=True)
  # timings
  for _ in range(2):
    t0 = time.perf_counter(); X, _c = truem.rollout(task.x_0, us, 0.0); np.asarray(X); dt_true = time.perf_counter() - t0
    t0 = time.perf_counter(); Xr, cr = law_roll(jp.asarray(task.x_0), jp.asarray(us), jp.asarray(trans.contact_smoothing)); np.asarray(Xr); dt_ret = time.perf_counter() - t0
  print(f'  true rollout {dt_true*1e3:.1f} ms, retraction {dt_ret*1e3:.1f} ms', flush=True)
