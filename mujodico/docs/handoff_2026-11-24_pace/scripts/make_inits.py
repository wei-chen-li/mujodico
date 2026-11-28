"""Diagnostic inits for PLF-V's --from-us (2026-11-24, PACE session).

For each gripper task and seed, from the certified witness controls:
  full : the whole witness (sanity: does PLF-V keep / polish a solution?)
  pre  : witness up to the first step where the grip command starts closing, then hold that control
         (the approach / pre-grasp is given; the solver must find squeeze + everything after)
  half : witness up to half of that approach, then hold (partial reach given)
Writes results/inits/<Task>_<kind>_s<seed>.npz with 'us' (N, nu) in the task's (offset) convention, and
prints the true-law metric of each init.

usage: JAX_PLATFORMS=cpu python make_inits.py Task1,Task2 a:b
"""
import os, sys, json
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(H, '..', '..', 'handoff_2026-11-23_bench', 'scripts')
sys.path.insert(0, BENCH)
import bench_tasks  # noqa: registers
from simtools import sim_true, metric
import witnesses as W

OUT = os.path.join(H, '..', 'results', 'inits')
os.makedirs(OUT, exist_ok=True)


def grip_close_step(task, us):
  m = task.model
  names = [m.actuator(i).name for i in range(m.nu)]
  g = names.index('a_grip')
  d = us[:, g] - us[0, g]
  idx = np.nonzero(d < -1e-4)[0]
  return int(idx[0]) if len(idx) else None


def held(us, k):
  out = us.copy()
  out[k:] = us[k - 1] if k > 0 else us[0]
  return out


if __name__ == '__main__':
  tasks = sys.argv[1].split(',')
  a, b = map(int, sys.argv[2].split(':'))
  rows = []
  for T in tasks:
    cls = bench_tasks.TASKS[T]
    for s in range(a, b):
      task = cls(s)
      us = np.asarray(W.WITNESS[T](task) if T in W.WITNESS else task.witness(), float)
      N = task.horizon
      k = grip_close_step(task, us)
      kinds = {'full': us}
      if k is not None:
        kinds['pre'] = held(us, k)
        kinds['half'] = held(us, max(1, k // 2))
      for kind, u in kinds.items():
        X = sim_true(task, u)
        r = metric(task, X[-1])
        np.savez(os.path.join(OUT, f'{T}_{kind}_s{s}.npz'), us=u)
        row = dict(task=T, seed=s, kind=kind, k_close=k, N=N, true_metric=round(r, 5))
        rows.append(row); print(json.dumps(row), flush=True)
  with open(os.path.join(OUT, 'inits.jsonl'), 'a') as f:
    for r in rows:
      f.write(json.dumps(r) + '\n')
