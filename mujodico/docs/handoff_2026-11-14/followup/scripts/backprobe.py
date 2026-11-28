"""Backtracking escalation probe: for WV failures, re-solve from an earlier true-law
window boundary b to the final goal over the remaining N-b steps."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wvcp
from wvcp import make_task, solve_to, cost, metric_Q, true_roll
T = sys.argv[1]; out = open(sys.argv[2], 'a'); Bs = [int(b) for b in sys.argv[3].split(',')]
D = os.path.dirname(wvcp.__file__)
R = [json.loads(l) for l in open(f'{D}/runs/WV/WV.jsonl')]
fails = [r['seed'] for r in R if r['task'] == T and not r['true_ok']]
wvcp.A.split = 0
for seed in fails:
  task = make_task(T, seed)
  d = np.load(f'{D}/runs/WV/WV_{T}_{seed}.npz'); xs0, us0 = d['xs'], d['us']
  row = dict(task=T, seed=seed, base=round(cost(metric_Q(task), task.x_goal, xs0[-1], task), 4))
  for b in Bs:
    log = []; tic = time.perf_counter()
    xs, us = solve_to(task, xs0[b], task.x_goal, task.horizon - b, 0.0, 0, log)
    uall = np.concatenate([us0[:b], us])
    xt = true_roll(task, task.x_0, uall)[0]
    g = cost(metric_Q(task), task.x_goal, xt[-1], task)
    row[b] = (round(g, 4), log[0]['returned'], round(time.perf_counter() - tic))
    if g < 0.01: break
  print(json.dumps(row), flush=True); out.write(json.dumps(row) + '\n'); out.flush()
