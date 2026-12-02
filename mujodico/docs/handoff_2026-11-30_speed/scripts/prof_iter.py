"""Per-iteration cost of the lifted IP-PAS on a recipe's planning model (2026-11-30 speed audit).

usage: [recipe env: PLAN_MODEL=.. ROUND_G=.. FFM=.. HOLD/FCAP/...] prof_iter.py <Task> [seed=0] [n_its=30] [margins=0,2e-9]

Applies plfv_dump.py's runtime patches exactly as a real run would (same env), then for each far-field-margin
marker (0 = the run's main model, 2e-9 = the BLUR_SCHED stage-1 model, 3e-9 = a RAMP model) builds the LMS solver
and prints: construction time, first solve (trace + XLA compile), steady ms per IP iteration with the exact dynamics
Hessian (hess 1) and with Gauss-Newton on the dynamics (hess 0), and linearize alone.  No result rows are written.
Extra env: PROF_DT=2 -> task with timestep x2 and horizon /2 (coarse-time debug model)."""
import os, sys, time, copy
MECH = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech/scripts'
D22 = os.path.join(MECH, '..', '..', 'handoff_2026-11-22', 'scripts')
D14 = os.path.join(MECH, '..', '..', 'handoff_2026-11-14', 'followup', 'scripts')
TASK = sys.argv[1]; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
NIT = int(sys.argv[3]) if len(sys.argv) > 3 else 30
MARGINS = [float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0,2e-9').split(',')]
t_start = time.perf_counter()
# --- apply the patches exactly as plfv_dump.py does (everything except its final runpy line) ---
src = open(os.path.join(MECH, 'plfv_dump.py')).read()
src = src.replace("runpy.run_path(os.path.abspath(LF), run_name='__main__')", '')
_argv = sys.argv
sys.argv = [os.path.join(MECH, 'plfv_dump.py'), TASK, f'{SEED}:{SEED + 1}', 'prof', '/dev/null']
exec(compile(src, os.path.join(MECH, 'plfv_dump.py'), 'exec'), {'__file__': os.path.join(MECH, 'plfv_dump.py'), '__name__': 'plfv'})
sys.argv = _argv
for p_ in (MECH, D22, D14):
  if p_ not in sys.path: sys.path.insert(0, p_)
import numpy as np, jax, jax.numpy as jp
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
import hard_tasks, extra_tasks  # noqa
from reloc_lms import LMS_KW
print(f'[prof] backend {jax.default_backend()} devices {len(jax.devices())} | imports + patches {time.perf_counter() - t_start:.1f} s', flush=True)

task = make_task(TASK, SEED)
if os.environ.get('PROF_DT'):
  k = int(os.environ['PROF_DT'])
  task = copy.copy(task); m = copy.deepcopy(task.model); m.opt.timestep *= k
  object.__setattr__(task, 'model', m); object.__setattr__(task, 'horizon', task.horizon // k)
  print(f'[prof] PROF_DT={k}: timestep {m.opt.timestep}, horizon {task.horizon}', flush=True)

def bench(f, *a, n=10):
  r = f(*a); jax.block_until_ready(r)
  t = time.perf_counter()
  for _ in range(n): r = f(*a)
  jax.block_until_ready(r); return (time.perf_counter() - t) / n * 1e3

for mk in MARGINS:
  kw = dict(LMS_KW, far_field_margin=LMS_KW['far_field_margin'] + mk)
  PH = dict(smoothing=1.0, iters=10, hess=[1.0, 0, 0], mu_init=1e-3, mu_min=1e-2)
  t0 = time.perf_counter()
  M = IppasLiftedMultipleShooting(task, smoothing_schedule=[PH], max_iter=NIT + 10, **kw)
  t_build = time.perf_counter() - t0
  sv = M.solver; sv.export_dir = None
  H = task.horizon; nw = M.transcription.nw
  x0 = np.tile(task.x_0, (H + 1, 1)); w0 = np.zeros((H, nw))
  res = {}
  for hname, hw in (('exact', 1.0), ('GN', 0.0)):
    prm = M._params(dict(PH, hess=[hw, 0, 0]))
    t0 = time.perf_counter(); S = sv.solve(prm, x0, w0, max_iter=NIT); jax.block_until_ready(S.cur.x); t_first = time.perf_counter() - t0
    ts = []
    for _ in range(2):
      t0 = time.perf_counter(); S = sv.solve(prm, x0, w0, max_iter=NIT); jax.block_until_ready(S.cur.x)
      ts.append((time.perf_counter() - t0) / max(int(S.it), 1) * 1e3)
    res[hname] = (t_first, min(ts), int(S.it))
  prm = M._params(PH)
  lin_f = jax.jit(lambda it_: sv._linearize(it_, prm))
  lin_ms = bench(lin_f, S.cur)
  print(f'[prof] {TASK} s{SEED} margin+{mk:g}: H={H} nx={task.nx} nu={task.nu} nw={nw} | build {t_build:.1f} s | '
        f'first solve (trace+compile) {res["exact"][0]:.1f} s | ms/IP-it exact {res["exact"][1]:.1f} ({res["exact"][2]} its) '
        f'GN {res["GN"][1]:.1f} ({res["GN"][2]} its) | linearize {lin_ms:.1f} ms', flush=True)
print(f'[prof] total {time.perf_counter() - t_start:.1f} s', flush=True)
