"""GPU trace of one IP-PAS window solve. usage: gputrace.py <Task> <seed> <outdir> [max_iter]"""
import sys, os, time
T, seed, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]; MI = int(sys.argv[4]) if len(sys.argv) > 4 else 30
H = 100
sys.argv = ['wvcp.py', T, str(seed), 'x', '/dev/null'] + os.environ.get('WV_ARGS', '').split()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax
import wvcp
wvcp.A = wvcp.ap.parse_args(sys.argv[1:])
from wvcp import make_task, window_task, solver, target
task = make_task(T, seed); K = int(np.ceil(task.horizon / H * 2))
m = solver(window_task(task, task.x_0, target(task, task.x_0, 2 / K), H, 1.0))
sv = m.solver; sv.export_dir = None
ph = m._phase(m.smoothing_schedule[1]); prm = m._params(ph)
init_x = np.tile(task.x_0, (H + 1, 1)); init_w = np.zeros((H, sv.nw))
S = sv.solve(prm, init_x, init_w, max_iter=MI); jax.block_until_ready(S.cur.x)
ts = []
for _ in range(3):
  t = time.perf_counter(); S = sv.solve(prm, init_x, init_w, max_iter=MI); jax.block_until_ready(S.cur.x); ts.append(time.perf_counter() - t)
print(f'{T}: its={int(S.it)} stats(kkt,evals,lins)={np.asarray(S.stats)} wall={min(ts)*1e3:.1f} ms -> {min(ts)/int(S.it)*1e3:.2f} ms/it', flush=True)
with jax.profiler.trace(OUT, create_perfetto_trace=True):
  S = sv.solve(prm, init_x, init_w, max_iter=MI); jax.block_until_ready(S.cur.x)
if os.environ.get('HLO_OUT'):
  fn = list(sv._compiled.values())[0]
  open(os.environ['HLO_OUT'], 'w').write(fn.as_text())
