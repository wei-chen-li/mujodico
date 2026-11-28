import sys, os, time
T, seed = sys.argv[1], int(sys.argv[2]); H = int(sys.argv[3]) if len(sys.argv) > 3 else 100
sys.argv = ['wvcp.py', T, str(seed), 'x', '/dev/null', '--inner', 'all', '--stop-tol', '0.001']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jp
import wvcp
wvcp.A = wvcp.ap.parse_args(sys.argv[1:])
from wvcp import make_task, window_task, solver, target
task = make_task(T, seed)
m = solver(window_task(task, task.x_0, target(task, task.x_0, 0.25), H, 1.0))
sv = m.solver; prm = dict(m._params(m._phase(m.smoothing_schedule[1]))); prm['stop_tol'] = jp.asarray(1e9)
x = jp.asarray(np.tile(task.x_0, (H + 1, 1))); w = jp.zeros((H, sv.nw))
f = jax.jit(lambda x, w: sv.stop_fn(x, w, prm)); f(x, w).block_until_ready()
t = time.perf_counter()
for _ in range(20): r = f(x, w)
r.block_until_ready(); print(f'{T} H={H}: one in-loop true-law check (gate passing) {(time.perf_counter()-t)/20*1e3:.1f} ms; per iteration at every=5: {(time.perf_counter()-t)/100*1e3:.1f} ms')
