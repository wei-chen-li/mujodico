"""Wall time of one compiled solve call vs its iteration cap (production export path).
usage: callcost.py <Task> <seed> [H]"""
import sys, os, time
T, seed = sys.argv[1], int(sys.argv[2]); H = int(sys.argv[3]) if len(sys.argv) > 3 else 100
sys.argv = ['wvcp.py', T, str(seed), 'x', '/dev/null', '--inner', 'all', '--stop-tol', '0.001', '--inner-every', '10']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax
import wvcp
wvcp.A = wvcp.ap.parse_args(sys.argv[1:])
from wvcp import make_task, window_task, solver, target
task = make_task(T, seed)
m = solver(window_task(task, task.x_0, target(task, task.x_0, 0.25), H, 1.0))
sv = m.solver
x = np.tile(task.x_0, (H + 1, 1)); w = np.zeros((H, sv.nw))
for stop in (0, 1):
  ph = m._phase(m.smoothing_schedule[1]); prm = m._params(ph)
  prm['stop_on'] = prm['stop_on'] * 0 + stop
  for k in (0, 1, 5, 26, 51, 101):
    S = sv.solve(prm, x, w, max_iter=k); np.asarray(S.cur.x)
    ts = []
    for _ in range(3):
      t = time.perf_counter(); S = sv.solve(prm, x, w, max_iter=k); np.asarray(S.cur.x); ts.append(time.perf_counter() - t)
    print(f'{T} H={H} stop_on={stop} cap {k:3d}: {min(ts)*1e3:7.1f} ms, its {int(S.it)}, status {int(S.status)}', flush=True)
