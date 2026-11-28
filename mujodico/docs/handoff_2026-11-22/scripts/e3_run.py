"""E3b/E3c/E3d: LMS vs B2 vs B1 under one harness (same phase schedule, same IP-PAS settings).
usage: e3_run.py <Task> <a:b> <variant LMS|B2|B1|B1h> <out.jsonl> [--mu0 1e-3] [--sched b001|d]
Rows: plan goal, true-law goal of the controls, per-phase time/iterations, consistency residual,
and for PushSphere2d the final alignment cosine between pusher->object and object->goal."""
import os, sys, json, time
import numpy as np, jax, jax.numpy as jp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas
import hard_tasks  # noqa
from explicit_lms import ExplicitLMS
from reloc_lms import LMS_KW

name, rng_, var, out = sys.argv[1:5]
args = sys.argv[5:]
opt = lambda k, d, f=str: f(args[args.index(k) + 1]) if k in args else d
mu0 = opt('--mu0', 1e-3, float)
hess_eq = 1.0 if var == 'B1h' else 0.0
P = lambda sm, it, mi, mm: dict(smoothing=sm, iters=it, mu_init=mi, mu_min=mm, hess=[1.0, hess_eq, 0.0])
sched = [P(1, 100, mu0, 1e-2), P(1, 100, 1e-3, 1e-4), P(0.1, 50, 1e-4, 1e-4), P(0.01, 50, 1e-4, 1e-4), P(0.001, 50, 1e-4, 1e-4)]
isc = opt('--iters-scale', 1.0, float)
sched = [dict(q, iters=int(round(q['iters'] * isc))) for q in sched]
if opt('--sched', 'b001') == 'd':
  sched = sched[:1]
a, b = (int(v) for v in rng_.split(':'))
J = lambda o: o.item() if hasattr(o, 'item') else (o.tolist() if hasattr(o, 'tolist') else str(o))
M = None
for seed in range(a, b):
  task = make_task(name, seed)
  if M is None:
    if var == 'LMS':
      M = IppasLiftedMultipleShooting(task, smoothing_schedule=sched, max_iter=100, **{k: v for k, v in LMS_KW.items() if k != 'best_tol'})
    else:
      M = ExplicitLMS(task, variant=var[:2], verbose=False, max_iter=max(q["iters"] for q in sched))
    truem = IppasLiftedMultipleShooting(task)
  else:
    M.update(task); truem.update(task)
  sc = lambda x: float(util.state_cost(task.Q, task.x_goal, x, task.quaternion_w_idxs)) if np.isfinite(x).all() else np.inf
  N, nu = task.horizon, task.nu
  xs = np.tile(np.asarray(task.x_0), (N + 1, 1))
  tic = time.perf_counter(); hist = []
  if var == 'LMS':
    w = np.zeros((N, M.transcription.nw))
    for ph in sched:
      t0 = time.perf_counter()
      S = M.solver.solve(M._params(ph), xs, w, max_iter=ph['iters'])
      xs, w = np.array(S.cur.x), np.array(S.cur.w)
      hist.append(dict(it=int(S.it), status=ippas.STATUS_NAMES.get(int(S.status)), plan_goal=sc(xs[-1]), t=time.perf_counter() - t0))
    us = w[:, :nu]
  else:
    r = M.solve(sched)
    xs, us, hist = r['xs'], r['us'], r['hist']
    for h in hist: h.pop('phase', None)
  t = time.perf_counter() - tic
  Xt, _ = truem.rollout(task.x_0, us, 0.0)
  tg = sc(Xt[-1])
  row = dict(task=name, label=var, seed=seed, mu0=mu0, plan_goal=sc(xs[-1]), true_goal=tg, true_ok=bool(tg < 0.01),
             plan_ok=bool(sc(xs[-1]) < 0.01), time=t, it=sum(h['it'] for h in hist),
             t_per_it=sum(h['t'] for h in hist[1:]) / max(sum(h['it'] for h in hist[1:]), 1), hist=hist)
  if name.startswith('PushSphere2d'):
    # alignment: pusher->object vs object->goal at the end of the plan, and the closest pusher-object distance
    pu, ob = xs[:, 0:2], xs[:, 2:4]
    g = task.x_goal[2:4]
    def cosang(k):
      a_ = ob[k] - pu[k]; b_ = g - ob[k]
      return float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-12))
    row['cos_start'] = cosang(0); row['cos_end_minus10'] = cosang(-11)
    row['min_dist'] = float(np.linalg.norm(ob - pu, axis=1).min())
  print(json.dumps({k: v for k, v in row.items() if k != 'hist'}, default=J), flush=True)
  with open(out, 'a') as fo:
    fo.write(json.dumps(row, default=J) + '\n')
