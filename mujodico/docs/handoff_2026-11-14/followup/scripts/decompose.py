"""Decompose open-loop error of saved plans into planning (inconsistency) vs modeling (smoothing).

For each plan (xs, us, cfs, mult):
  plan      : the optimizer's trajectory
  smooth    : rollout of the plan's controls under the smoothed law it was planned with (eps*mult)
  true      : rollout under the unsmoothed law
  e_cons  = |obj(plan) - obj(smooth)|   -> planning error: plan is not a trajectory of its own model
  e_model = |obj(smooth) - obj(true)|   -> modeling error: smoothed law != true law
Also: the smoothed-law model at the TRUE-replay states, i.e. replay under eps*mult from the same us at
smaller eps (0.1x, 0.01x) to see how the gap closes.
usage: decompose.py <Task> <npz_glob_prefix> <seeds a:b> <rows.jsonl> <out.jsonl>
"""
import sys, os, json, glob
import numpy as np
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hard_tasks  # noqa

name, prefix, rng_, rows_path, out = sys.argv[1:6]
a, b = map(int, rng_.split(':'))
rows = {json.loads(l)['seed']: json.loads(l) for l in open(rows_path) if json.loads(l)['task'] == name}
sm = truem = None
res = []
for seed in range(a, b):
  f = f'{prefix}_{name}_{seed}.npz'
  if not os.path.exists(f): continue
  task = make_task(name, seed)
  if sm is None:
    sm = IppasLiftedMultipleShooting(task, far_field_margin=0.01, match_lookahead=True)
    truem = IppasLiftedMultipleShooting(task)
  else:
    sm.update(task); truem.update(task)
  z = np.load(f)
  xs, us, mult = z['xs'], z['us'], float(z['mult']) if 'mult' in z else 1.0
  obj_i = [i for i in range(task.model.nq) if task.Q[i, i] > 0]
  def ang(x): return x[-1, obj_i]
  xsm, _ = sm.rollout(xs[0], us, mult)
  xt, _ = truem.rollout(xs[0], us, 0.0)
  extra = {}
  for f2 in (0.1, 0.01, 0.001):
    if mult * f2 >= 1e-4:
      xe, _ = sm.rollout(xs[0], us, mult * f2)
      extra[f'{mult*f2:g}'] = float(np.abs(ang(xe) - ang(xs)).max())
  # time the true replay first leaves the plan (object dofs, 0.05 rad / 1 cm)
  dev = np.abs(xt[:, obj_i] - xs[:, obj_i]).max(1)
  devs = np.abs(xsm[:, obj_i] - xs[:, obj_i]).max(1)
  k_true = int(np.argmax(dev > 0.05)) if (dev > 0.05).any() else -1
  k_sm = int(np.argmax(devs > 0.05)) if (devs > 0.05).any() else -1
  r = rows.get(seed, {})
  res.append(dict(task=name, seed=seed, mult=mult, returned=r.get('returned'), resid=r.get('resid'),
                  plan_goal=r.get('goal'), true_goal=r.get('true_goal'),
                  e_cons=float(np.abs(ang(xsm) - ang(xs)).max()),
                  e_model=float(np.abs(ang(xt) - ang(xsm)).max()),
                  e_total=float(np.abs(ang(xt) - ang(xs)).max()),
                  k_leave_true=k_true, k_leave_smooth=k_sm, N=us.shape[0], lower_eps=extra))
  print(json.dumps(res[-1]), flush=True)
with open(out, 'w') as fo:
  for q in res: fo.write(json.dumps(q) + '\n')
