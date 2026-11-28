"""Time solve_many over B windows vs one sequential single-start solve."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wvcp
from wvcp import make_task, window_task, solver, target, true_roll, cost, metric_Q, STARTS
T, seed = sys.argv[1], int(sys.argv[2]); Bs = [int(b) for b in sys.argv[3].split(',')]
task = make_task(T, seed); dt = task.model.opt.timestep; W = int(round(1 / dt)); H = 2 * W
K = int(np.ceil(task.horizon / W))
m = solver(window_task(task, task.x_0, target(task, task.x_0, 2 / K), H, 1.0))
items = []
for j in range(max(Bs)):
  x0 = task.x_0.copy(); g = target(task, x0, min(1, (j % K + 2) / K))
  items.append((window_task(task, x0, g, H, 1.0), {'xs': np.tile(x0, (H + 1, 1)), 'us': np.zeros((H, task.nu))}, STARTS[0]))
m.starts = [STARTS[0]]
for rep in range(2):
  tic = time.perf_counter(); m.update(items[0][0]); r = m.solve(items[0][1], verbose=False)
  print(json.dumps(dict(mode='seq1', rep=rep, t=round(time.perf_counter() - tic, 2), its=[p['iterations'] for p in m.phases])), flush=True)
for B in Bs:
  for rep in range(2):
    tic = time.perf_counter(); out = m.solve_many(items[:B])
    print(json.dumps(dict(mode='many', B=B, rep=rep, t=round(time.perf_counter() - tic, 2),
                          its=[p['iterations'] for p in out[0]['phases']],
                          same_as_seq=float(np.abs(out[0]['us'] - r['us']).max()))), flush=True)
