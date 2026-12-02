"""Run one baseline on one task over seeds; judge each plan with the honest law (bl_common.judge); append rows.

  python run_baseline.py --method lms_ippas --task PushT2dHard --seeds 0,1,2 [--label L] [--out results/x.jsonl]
         [--opt key=value ...]      (method options, parsed as JSON when possible)
  python run_baseline.py --method cmaes --suite planar_push

A method module `methods/<name>.py` defines `make(task_name, opts) -> obj` with
    obj.solve(task, seed) -> dict(us=(N, nu) array, info=dict)      (info must be JSON-serialisable)
Construction happens once per task (per process), so compile time is paid once and reported separately (row 'first').
Seeds already present in --out for (label, task) are skipped (resume).
"""
import argparse
import importlib
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as C  # noqa: E402


def _parse_opts(kvs):
  out = {}
  for kv in kvs or []:
    k, v = kv.split('=', 1)
    try:
      out[k] = json.loads(v)
    except json.JSONDecodeError:
      out[k] = v
  return out


def _seeds(s):
  if ':' in s:
    a, b = map(int, s.split(':'))
    return list(range(a, b))
  return [int(x) for x in s.split(',') if x]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--method', required=True)
  ap.add_argument('--task')
  ap.add_argument('--seeds', default='0')
  ap.add_argument('--suite')
  ap.add_argument('--label')
  ap.add_argument('--out')
  ap.add_argument('--no-fine', action='store_true')
  ap.add_argument('--opt', nargs='*')
  a = ap.parse_args()
  opts = _parse_opts(a.opt)
  label = a.label or a.method
  out = a.out or os.path.join(C.DOCS, 'handoff_2026-12-01_baselines', 'results', f'{label}.jsonl')
  C.enable_honest_law()
  mod = importlib.import_module(f'methods.{a.method}')
  jobs = ([(t, list(s)) for t, s in C.SUITES[a.suite].items()] if a.suite else [(a.task, _seeds(a.seeds))])
  for tname, seeds in jobs:
    done = {r['seed'] for r in C.read_rows(out) if r.get('label') == label and r.get('task') == tname}
    todo = [s for s in seeds if s not in done]
    if not todo:
      continue
    solver = None
    for i, seed in enumerate(todo):
      task = C.make_task(tname, seed)
      row = dict(method=a.method, label=label, task=tname, seed=seed, opts=opts)
      try:
        t0 = time.perf_counter()
        if solver is None:
          solver = mod.make(tname, opts)
          row['build_s'] = time.perf_counter() - t0
          row['first'] = True
        t1 = time.perf_counter()
        res = mod.solve(solver, task, seed) if hasattr(mod, 'solve') else solver.solve(task, seed)
        row['solve_s'] = time.perf_counter() - t1
        us = res['us']
        row['info'] = res.get('info', {})
        row.update(C.judge(tname, seed, us, task=task, fine=not a.no_fine))
        C.write_row(out, row, us)
      except Exception as e:  # keep going; record the failure
        row['error'] = repr(e)[:500]
        row['traceback'] = traceback.format_exc()[-2000:]
        row['success'] = False
        C.write_row(out, row)


if __name__ == '__main__':
  main()
