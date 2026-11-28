import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wvcp
from wvcp import make_task, solve_to, cost, metric_Q
T = 'FingersSphere2dRandomizedHardLong'
R = [json.loads(l) for l in open(f'{wvcp.os.path.dirname(wvcp.__file__)}/runs/WV/WV.jsonl')]
fails = [r['seed'] for r in R if r['task'] == T and not r['true_ok']]
wvcp.A.split = 0
out = open(sys.argv[1], 'a')
for seed in fails:
  task = make_task(T, seed)
  d = np.load(f'{os.path.dirname(wvcp.__file__)}/runs/WV/WV_{T}_{seed}.npz')
  x150 = d['xs'][150]
  if seed == fails[0]: print('Q', np.diag(task.Q), 'Qf', np.diag(task.Qf), 'R', np.diag(task.R) if np.ndim(task.R) == 2 else task.R)
  row = dict(seed=seed)
  for s in [1, 10, 100]:
    log = []; tic = time.perf_counter()
    xs, us = solve_to(task, x150, task.x_goal, 50, 0.0, 0, log, qf_scale=s)
    row[s] = (round(cost(metric_Q(task), task.x_goal, xs[-1], task), 4), log[0]['returned'], round(time.perf_counter() - tic))
  print(json.dumps(row), flush=True); out.write(json.dumps(row) + '\n'); out.flush()
