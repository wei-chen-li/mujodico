"""Sub-goal decomposition for large object rotations (no random restarts).

Split the goal rotation into K equal sub-goals over K equal sub-horizons, solve each sub-problem
from the previous sub-plan's final state with ONE deterministic start, concatenate, then polish
the full-horizon problem from the concatenation (polish + eps-homotopy phases only).

usage: subgoal.py <Task> <seeds a:b> <label> <K> <out.jsonl> [save_dir]
"""
import sys, os, json, time, copy
import numpy as np
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hard_tasks  # noqa

name, rng_, label, K, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
save = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != '-' else None
RESET = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0   # finger-posture weight at intermediate sub-goals
a, b = map(int, rng_.split(':'))
H3 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'H3.json')))
base_kw = {k: v for k, v in H3.items() if k not in ('starts', 'smoothing_schedule')}
sched = H3['smoothing_schedule']
D = dict(sched[0], mu_init=1e-3)           # single deterministic start (mu0 = 1e-3)
full_sched = [D] + sched[1:]               # discover, polish, homotopy
polish_sched = sched[1:]                    # polish + homotopy (warm start from concatenation)
ROT = None                                  # object rotation qpos index (hinge with goal weight), set per task

def sub_task(task, x0, ang, H, reset=0.0):
  t = copy.copy(task)
  g = task.x_goal.copy(); g[ROT] = ang
  if reset > 0:   # intermediate sub-goal: also return the actuated joints to their initial posture (regrasp)
    m = task.model
    act = [int(m.jnt_qposadr[m.actuator_trnid[a, 0]]) for a in range(m.nu)]
    Q, Qf = task.Q.copy(), task.Qf.copy()
    for i in act: g[i] = task.x_0[i]; Q[i, i] = reset; Qf[i, i] = 100 * reset
    object.__setattr__(t, 'Q', Q); object.__setattr__(t, 'Qf', Qf)
  object.__setattr__(t, 'x_0', np.asarray(x0).copy())
  object.__setattr__(t, 'x_goal', g)
  object.__setattr__(t, 'horizon', H)
  return t

def cost(task, x): return float(util.state_cost(task.Q, task.x_goal, x, task.quaternion_w_idxs))

sub_ms = {}; full_m = true_m = None
for seed in range(a, b):
  task = make_task(name, seed)
  if ROT is None:
    m = task.model
    ROT = [i for i in range(m.nq) if task.Q[i, i] > 0 and m.jnt_type[int(np.searchsorted(m.jnt_qposadr, i, 'right') - 1)] == 3][0]
  N = task.horizon
  th0, th = task.x_0[ROT], task.x_goal[ROT]
  tic = time.perf_counter()
  x0 = task.x_0.copy(); XS, US, CF, subinfo = [x0[None]], [], [], []
  for j in range(1, K + 1):
    Hs = N // K if j < K else N - (N // K) * (K - 1)
    st = sub_task(task, x0, th0 + (th - th0) * j / K, Hs, RESET if j < K else 0.0)
    if Hs not in sub_ms:
      sub_ms[Hs] = IppasLiftedMultipleShooting(st, **base_kw, smoothing_schedule=full_sched)
    else:
      sub_ms[Hs].update(st)
    sub_m = sub_ms[Hs]
    r = sub_m.solve({'xs': np.tile(x0, (Hs + 1, 1)), 'us': np.zeros((Hs, task.nu))}, verbose=False)
    subinfo.append(dict(goal=cost(st, r['xs'][-1]), returned=sub_m.returned,
                        rot_deg=float(np.rad2deg(r['xs'][-1][ROT])), fingers_deg=np.rad2deg(r['xs'][-1][:4]).round(1).tolist()))
    XS.append(r['xs'][1:]); US.append(r['us']); CF.append(r['cfs'])
    x0 = r['xs'][-1].copy()
  xs, us, cfs = np.concatenate(XS), np.concatenate(US), np.concatenate(CF)
  if true_m is None: true_m = IppasLiftedMultipleShooting(task)
  else: true_m.update(task)
  cat_true = cost(task, true_m.rollout(xs[0], us, 0.0)[0][-1])
  # polish the full problem from the concatenation
  if full_m is None:
    full_m = IppasLiftedMultipleShooting(task, **base_kw, smoothing_schedule=polish_sched)
  else:
    full_m.update(task)
  r = full_m.solve({'xs': xs, 'us': us, 'cfs': cfs}, verbose=False)
  pol_true = cost(task, true_m.rollout(r['xs'][0], r['us'], 0.0)[0][-1])
  t = time.perf_counter() - tic
  row = dict(task=name, label=label, seed=seed, K=K, reset=RESET, goal_deg=float(np.rad2deg(th)), sub=subinfo,
             concat_goal=cost(task, xs[-1]), concat_true=cat_true,
             polish_goal=cost(task, r['xs'][-1]), polish_true=pol_true, polish_returned=full_m.returned,
             ret_smoothing=full_m.returned_smoothing,
             # returned plan: the polished one if it passed the consistency test, else the concatenation
             true_ok=bool(pol_true < 0.01) if full_m.returned.startswith('accepted') else bool(cat_true < 0.01),
             time=t)
  if save:
    os.makedirs(save, exist_ok=True)
    np.savez(f'{save}/{label}_{name}_{seed}.npz', xs=r['xs'], us=r['us'], cfs=r['cfs'], mult=full_m.returned_smoothing,
             cat_xs=xs, cat_us=us, cat_cfs=cfs)
  print(json.dumps(row), flush=True)
  with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
