"""E0c: stall-triggered continuation (the baseline component A must beat).
One-start B001 solve from x0 (held init).  On a verified (true-law, open-loop) miss: find the
stall step t_s of the true-law rollout, commit that rollout up to t_c >= t_s (t_c chosen so that
the remaining horizon is a multiple of 25 steps: few distinct compiled horizons), re-solve the
remaining horizon from the true state with the same one-start recipe and a held init.  Repeat up
to --rounds times.  The returned controls are judged by one true-law rollout from x0.
usage: e0c_cont.py <Task> <a:b> <label> <out.jsonl> [--rounds 3] [--from-plans DIR LABEL] [--quant 25]"""
import os, sys, json, time, copy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
import hard_tasks  # noqa
from reloc_lms import B001, LMS_KW
from e0b_stall import stall_step

name, rng_, label, out = sys.argv[1:5]
args = sys.argv[5:]
rounds = int(args[args.index('--rounds') + 1]) if '--rounds' in args else 3
quant = int(args[args.index('--quant') + 1]) if '--quant' in args else 25
plans = (args[args.index('--from-plans') + 1], args[args.index('--from-plans') + 2]) if '--from-plans' in args else None
sched = json.loads(os.environ['SCHED']) if os.environ.get('SCHED') else B001
a, b = (int(v) for v in rng_.split(':'))
methods = {}
truem = None


def method_for(task, H):
  t = copy.copy(task)
  object.__setattr__(t, 'horizon', int(H))
  if H not in methods:
    methods[H] = IppasLiftedMultipleShooting(t, smoothing_schedule=sched, max_iter=100, **LMS_KW)
  else:
    methods[H].update(t)
  return methods[H], t


def solve_from(task, x0, H):
  M, t = method_for(task, H)
  object.__setattr__(t, 'x_0', np.asarray(x0).copy())
  M.update(t)
  xs0 = np.tile(np.asarray(x0), (H + 1, 1))
  r = M.solve({'xs': xs0, 'us': np.zeros((H, task.nu))}, iterations=350, verbose=False)
  return r['us'], r['iterations']


for seed in range(a, b):
  task = make_task(name, seed)
  N = task.horizon
  if truem is None:
    truem = IppasLiftedMultipleShooting(task)
  else:
    truem.update(task)
  sc = lambda x: float(util.state_cost(task.Q, task.x_goal, x, task.quaternion_w_idxs)) if np.isfinite(x).all() else np.inf
  tic = time.perf_counter()
  its = 0
  if plans is not None:
    us = np.load(f'{plans[0]}/{plans[1]}_{name}_{seed}.npz')['us']
  else:
    us, it = solve_from(task, task.x_0, N); its += it
  X, _ = truem.rollout(task.x_0, us, 0.0)
  c = np.array([sc(x) for x in X])
  hist = [dict(round=0, t_c=0, true_goal=c[-1])]
  t_prev = 0
  for k in range(rounds):
    if c[-1] < 0.01:
      break
    ts = max(stall_step(c[t_prev:]) + t_prev, t_prev + 1)
    H = ((N - ts) // quant) * quant
    if H < quant:
      hist.append(dict(round=k + 1, note='no time left', stall=int(ts)))
      break
    t_c = N - H
    us_new, it = solve_from(task, X[t_c], H); its += it
    us_c = np.concatenate([us[:t_c], us_new])
    Xc, _ = truem.rollout(task.x_0, us_c, 0.0)
    cc = np.array([sc(x) for x in Xc])
    h = dict(round=k + 1, stall=int(ts), t_c=int(t_c), H=int(H), true_goal=float(cc[-1]), prev=float(c[-1]))
    hist.append(h)
    print('   ', h, flush=True)
    # keep the continuation only if it does not end worse (true law)
    if cc[-1] < c[-1]:
      us, X, c, t_prev = us_c, Xc, cc, t_c
    else:
      t_prev = t_c   # stalled again at the same place: next round looks later
  t = time.perf_counter() - tic
  row = dict(task=name, label=label, seed=seed, true_goal=float(c[-1]), true_ok=bool(c[-1] < 0.01),
             first_goal=float(hist[0]['true_goal']), rounds=len(hist) - 1, it=its, time=t, hist=hist)
  print(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)
  with open(out, 'a') as fo:
    fo.write(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + '\n')
  if os.environ.get('SAVE_DIR'):
    os.makedirs(os.environ['SAVE_DIR'], exist_ok=True)
    np.savez(f"{os.environ['SAVE_DIR']}/{label}_{name}_{seed}.npz", xs=X, us=us)
