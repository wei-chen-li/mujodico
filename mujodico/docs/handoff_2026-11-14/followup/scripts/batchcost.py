"""Per-iteration wall cost of one window solve vs the same solve vmapped over B
copies (B starts racing).  usage: batchcost.py <Task> <seed> [H]  (WV_ARGS env for wvcp flags)"""
import sys, os, time
T, seed = sys.argv[1], int(sys.argv[2]); H = int(sys.argv[3]) if len(sys.argv) > 3 else 100
sys.argv = ['wvcp.py', T, str(seed), 'x', '/dev/null'] + os.environ.get('WV_ARGS', '').split()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jp
import wvcp
wvcp.A = wvcp.ap.parse_args(sys.argv[1:])
from wvcp import make_task, window_task, solver, target
from mujodico.trajopt._src.fatrop_ref import ippas
task = make_task(T, seed); K = int(np.ceil(task.horizon / H * 2))
m = solver(window_task(task, task.x_0, target(task, task.x_0, 2 / K), H, 1.0))
sv = m.solver; sv.export_dir = None
ph = m._phase(m.smoothing_schedule[1]); prm = dict(m._params(ph)); prm.pop('stop_on', None)
x0 = np.tile(task.x_0, (H + 1, 1)); w0 = np.zeros((H, sv.nw)); NI = 60
f1 = jax.jit(sv._solve_impl)
def run(f, *a):
  S = f(*a); jax.block_until_ready(S.cur.x)
  t = time.perf_counter(); S = f(*a); jax.block_until_ready(S.cur.x)
  return time.perf_counter() - t, S
t1, S1 = run(f1, prm, jp.asarray(x0), jp.asarray(w0), jp.asarray(NI))
print(f'{T} H={H} single: {t1/int(S1.it)*1e3:.1f} ms/it ({int(S1.it)} its)', flush=True)
for B in (2, 3):
  in_ax = jax.tree.map(lambda _: None, prm)
  fB = jax.jit(jax.vmap(sv._solve_impl, in_axes=(in_ax, 0, 0, None), axis_name='many'))
  ippas.VMAP_AXIS[0] = 'many'
  try:
    low = fB.lower(prm, jp.stack([x0] * B), jp.stack([w0] * B), jp.asarray(NI))
  finally:
    ippas.VMAP_AXIS[0] = None
  c = low.compile(compiler_options={'xla_gpu_enable_triton_gemm': False})
  xs = jp.stack([x0] * B); ws = jp.stack([w0 + 1e-3 * b for b in range(B)])  # distinct members
  tB, SB = run(c, prm, xs, ws, jp.asarray(NI))
  its = int(np.max(np.asarray(SB.it)))
  print(f'  batch {B}: {tB/its*1e3:.1f} ms per (batched) it, {its} its max -> {tB/its/(t1/int(S1.it)):.2f}x single', flush=True)
