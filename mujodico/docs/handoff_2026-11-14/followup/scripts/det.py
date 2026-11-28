"""Determinism probe: solve the same window N times in one process; compare bitwise.
usage: det.py <Task> <seed> <reps>   (set XLA_FLAGS externally to test flags)"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wvcp
from wvcp import make_task, window_task, solver, target, true_roll, cost, metric_Q
T, seed, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
task = make_task(T, seed)
dt = task.model.opt.timestep; W = int(round(1.0 / dt)); H = 2 * W
K = int(np.ceil(task.horizon / W))
goal = target(task, task.x_0, 2 / K)
m = solver(window_task(task, task.x_0, goal, H, 1.0))
init = {'xs': np.tile(task.x_0, (H + 1, 1)), 'us': np.zeros((H, task.nu))}
outs = []
for i in range(reps):
  tic = time.perf_counter(); r = m.solve(init, verbose=False); t = time.perf_counter() - tic
  xt = true_roll(task, task.x_0, r['us'])[0]
  outs.append((r['us'], [p['iterations'] for p in m.phases]))
  print(json.dumps(dict(rep=i, t=round(t, 1), its=outs[-1][1], miss=cost(metric_Q(task), goal, xt[-1], task),
                        maxdiff=float(np.abs(r['us'] - outs[0][0]).max()))), flush=True)
