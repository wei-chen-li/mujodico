"""Per-iteration solve time under per-compile XLA options. usage: flagtime.py <Task> '<json opts>' [max_iter]
Prints ms/it and max |x - ref| against a saved reference (FT_REF=path, written if absent)."""
import sys, os, time, json
T, OPTS = sys.argv[1], json.loads(sys.argv[2]); MI = int(sys.argv[3]) if len(sys.argv) > 3 else 30
sys.argv = ['wvcp.py', T, '0', 'x', '/dev/null'] + os.environ.get('WV_ARGS', '').split()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jp
import wvcp; wvcp.A = wvcp.ap.parse_args(sys.argv[1:])
from wvcp import make_task, window_task, solver, target
H = 100
task = make_task(T, 0); K = int(np.ceil(task.horizon / H * 2))
m = solver(window_task(task, task.x_0, target(task, task.x_0, 2 / K), H, 1.0))
sv = m.solver; sv.export_dir = None
ph = m._phase(m.smoothing_schedule[1]); prm = m._params(ph)
if os.environ.get('NOSTOP'): prm = {k: v for k, v in prm.items() if k != 'stop_on'}
args = (prm, jp.asarray(np.tile(task.x_0, (H + 1, 1))), jp.asarray(np.zeros((H, sv.nw))), jp.asarray(MI))
t0 = time.perf_counter()
fn = sv._solve.lower(*args).compile(compiler_options=OPTS) if OPTS else sv._solve.lower(*args).compile()
tc = time.perf_counter() - t0
S = fn(*args); jax.block_until_ready(S.cur.x)
ts = []
for _ in range(5):
  t = time.perf_counter(); S = fn(*args); jax.block_until_ready(S.cur.x); ts.append(time.perf_counter() - t)
x = np.asarray(S.cur.x); it = int(S.it)
ref = os.environ.get('FT_REF')
d = float('nan')
if ref:
  if os.path.exists(ref): r = np.load(ref); d = float(np.abs(r - x).max()) if r.shape == x.shape else float('nan')
  else: np.save(ref, x)
print(f'{T} opts={OPTS} its={it} stats={np.asarray(S.stats).tolist()} {min(ts)/it*1e3:.2f} ms/it (median {np.median(ts)/it*1e3:.2f}) compile={tc:.0f}s maxdiff={d:.2e}', flush=True)
