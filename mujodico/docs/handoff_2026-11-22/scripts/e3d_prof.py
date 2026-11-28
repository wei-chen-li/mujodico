"""E3d: per-iteration cost of LMS (SAP solve in the equality, condensed forces) vs B2 (explicit
equality, no condensation) vs B1, same IP-PAS settings, one window from the held init.
usage: e3d_prof.py <Task> <H> [variants LMS,B2,B1]"""
import os, sys, time, copy
import numpy as np, jax, jax.numpy as jp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
import hard_tasks  # noqa
from explicit_lms import ExplicitLMS
from reloc_lms import LMS_KW

T, H = sys.argv[1], int(sys.argv[2])
vs = sys.argv[3].split(',') if len(sys.argv) > 3 else ['LMS', 'B2', 'B1']
task = copy.copy(make_task(T, 0)); object.__setattr__(task, 'horizon', H)
PH = dict(smoothing=1, iters=100, hess=[1, 0, 0], mu_init=1e-3, mu_min=1e-2)
def bench(f, *a, n=10):
  r = f(*a); jax.block_until_ready(r)
  t = time.perf_counter()
  for _ in range(n): r = f(*a)
  jax.block_until_ready(r); return (time.perf_counter() - t) / n * 1e3
for v in vs:
  if v == 'LMS':
    M = IppasLiftedMultipleShooting(task, smoothing_schedule=[PH], max_iter=100, **{k: q for k, q in LMS_KW.items() if k != 'best_tol'})
    sv, prm = M.solver, M._params(PH)
    nw = M.transcription.nw
  else:
    M = ExplicitLMS(task, variant=v, max_iter=100)
    sv, prm = M.solver, M.prm(1.0, 1e-3, 1e-2)
    nw = M.nw
  sv.export_dir = None
  x0 = np.tile(task.x_0, (H + 1, 1)); w0 = np.zeros((H, nw))
  if v == 'B1':
    w0 = M.init_w(x0, np.zeros((H, task.nu)))
  S = sv.solve(prm, x0, w0, max_iter=40)
  jax.block_until_ready(S.cur.x)
  ts = []
  for _ in range(2):
    t = time.perf_counter(); S = sv.solve(prm, x0, w0, max_iter=40); jax.block_until_ready(S.cur.x)
    ts.append((time.perf_counter() - t) / max(int(S.it), 1) * 1e3)
  it = S.cur
  lin_f = jax.jit(lambda it_: sv._linearize(it_, prm))
  cons_f = jax.jit(lambda x, w: jax.vmap(sv._cons, in_axes=(0, 0, 0, None))(x[:-1], w, x[1:], prm))
  lin_ms = bench(lin_f, it); cons_ms = bench(cons_f, it.x, it.w)
  print(f'{T} H={H} {v}: nw={sv.nw} ne={sv.ne} ni={sv.ni} | per-iteration {min(ts):.1f} ms ({int(S.it)} its) | linearize {lin_ms:.1f} ms | constraint eval {cons_ms:.1f} ms', flush=True)
