"""Validate the dead-end test on stored plans (2026-11-27 diag).  usage (repo root): check_deadend.py <set> [args]
sets: final <plans dir> <label> <judge task> <a:b> [plan task]   -- test at the final state of each plan's true rollout
      handoff <dump dir> <label> <task> <a:b> <rows jsonl>        -- first-exploration hand-off (last 'ip' record's Uro)
      gate <plans dir> <label> <task> <a:b>                        -- old examples: states at N/3, N/2, 2N/3 and N"""
import os, sys, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-25_mech', 'scripts'))
import numpy as np
import mechlib as M
sys.path.insert(0, HERE)
import diag_tasks  # noqa
import deadend as DE
from simtools import sim_true
from mujodico.examples.methods import util
from mujodico.examples import benchmark_ippas as B
for _m in ('hard_tasks', 'extra_tasks'):   # gate tasks registered outside benchmark_ippas (PushT2dHard, *Hard*)
  try:
    __import__(_m)
  except Exception as _e:
    print('import', _m, 'failed:', _e)
T = M.T


def task_of(name, s):
  return T.TASKS[name](s) if name in T.TASKS else B.make_task(name, s)


def metric(t, x):
  return float(util.state_cost(np.asarray(getattr(t, 'metric_Q', t.Q)), np.asarray(t.x_goal), x, t.quaternion_w_idxs))


def line(tag, t, X, k=None):
  r = DE.test(t, X, k=k)
  x = X[-1] if k is None else X[k]
  return r, (f"{tag} metric {metric(t, x):.4f} {'REACHABLE' if r['reachable'] else 'DEAD-END '} frac {r.get('frac', 1.0):.2f} feasible {r.get('feasible')} "
             f"| used {r.get('n_used')} env {r.get('n_env')} | " + ' '.join(f'{a}:{b}' for a, b in r.get('tried', {}).items()))


mode = sys.argv[1]
if mode == 'final':
  pdir, lab, judge, rng = sys.argv[2:6]; ptask = sys.argv[6] if len(sys.argv) > 6 else judge
  a, b = map(int, rng.split(':')); n = nd = 0
  for s in range(a, b):
    f = os.path.join(pdir, f'{lab}_{ptask}_{s}.npz')
    if not os.path.exists(f):
      continue
    t = task_of(judge, s); X = sim_true(t, np.load(f)['us'])
    r, txt = line(f'{lab} s{s:2d}', t, X); print(txt, flush=True)
    n += 1; nd += not r['reachable']
  print(f'== final {lab} {judge}: dead-end {nd}/{n}')
elif mode == 'handoff':
  ddir, lab, task, rng, rows = sys.argv[2:7]
  a, b = map(int, rng.split(':'))
  ok = {}
  for l in open(rows):
    rr = json.loads(l)
    if rr['label'] == lab:
      ok[rr['seed']] = rr['true_ok']
  tab = {}
  for s in range(a, b):
    f = os.path.join(ddir, f'{lab}_{s}.pkl')
    if not os.path.exists(f):
      continue
    recs = pickle.load(open(f, 'rb')); first = []
    for rec in recs:
      if rec['kind'] != 'ip' or (first and rec['it'] < first[-1]['it']):
        break
      first.append(rec)
    rec = first[-1]; t = task_of(task, s)
    U = np.asarray(rec['Uro']) if rec.get('Uro') is not None else None
    if U is None or U.ndim != 2:
      print(f's{s}: no read-out controls'); continue
    X = sim_true(t, U[:, :t.nu])
    r, txt = line(f'{lab} s{s:2d} hand-off it {int(rec["it"])} (final solved {ok.get(s)})', t, X); print(txt, flush=True)
    key = (bool(ok.get(s)), r['reachable']); tab[key] = tab.get(key, 0) + 1
  print('== handoff table (solved, reachable): count ->', tab)
elif mode == 'gate':
  pdir, lab, task, rng = sys.argv[2:6]
  a, b = map(int, rng.split(':')); n = nd = 0
  for s in range(a, b):
    f = os.path.join(pdir, f'{lab}_{task}_{s}.npz')
    if not os.path.exists(f):
      continue
    t = task_of(task, s); us = np.load(f)['us']
    if us.shape[0] != t.horizon:
      print(f's{s}: horizon mismatch'); continue
    X = sim_true(t, us); N = X.shape[0] - 1
    for k in (N // 3, N // 2, 2 * N // 3, N):
      r, txt = line(f'{task} s{s:2d} k {k:3d}/{N}', t, X, k=k); print(txt, flush=True)
      if metric(t, X[k]) >= 0.01:
        n += 1; nd += not r['reachable']
  print(f'== gate {task}: dead-end {nd}/{n} unsolved states')
