"""Per-iteration view of recipe R's first two bursts (diagnostic only; no package edits).
A: one continuous solve from do-nothing at smoothing 1 (discovery barrier), read at several iteration counts.
B: second burst variants started from the 20-iteration point:
   roll01  = R (rollout restart at smoothing 0.1)     roll1 = rollout restart, smoothing stays 1
   iter01  = restart from the iterate at smoothing 0.1 (fresh duals/barrier/filter, no projection)
usage: diag_burst.py <Task> <a:b> <out.jsonl>"""
import os, sys, json
import numpy as np
import jax, jax.numpy as jp
H = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H + '/handoff_2026-11-22/scripts')
sys.path.insert(0, H + '/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
import hard_tasks  # noqa
from reloc_lms import LMS_KW

name, rng_, out = sys.argv[1:4]
mu0 = float(os.environ.get('MU0', 1e-3))
a, b = (int(v) for v in rng_.split(':'))
PH = lambda sm, mi, mm: dict(smoothing=sm, iters=100, hess=[1, 0, 0], mu_init=mi, mu_min=mm)
lms = None
for seed in range(a, b):
  task = make_task(name, seed)
  if lms is None:
    lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[PH(1, mu0, 1e-2)], max_iter=100, **LMS_KW)
    trans = lms.transcription
    nu = task.nu; N = task.horizon; ncf = trans.nw - nu
    truem = IppasLiftedMultipleShooting(task)
    def _law_roll(x0, us, eps):
      def step(x, u):
        cf = -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)
        return trans.dynamics(x, jp.concatenate([u, cf])), (x, cf)
      xN, (X, cfs) = jax.lax.scan(step, x0, us)
      return jp.concatenate([X, xN[None]]), cfs
    law_roll = jax.jit(_law_roll)
    cons = jax.jit(jax.vmap(lambda x, w, eps: trans.stage_equality(x, w, None, eps), in_axes=(0, 0, None)))
  else:
    lms.update(task); truem.update(task)
  Qm = getattr(task, 'metric_Q', task.Q)
  sc = lambda x: float(util.state_cost(Qm, task.x_goal, x, task.quaternion_w_idxs)) if np.isfinite(x).all() else np.inf
  def tg(us):
    X, _ = truem.rollout(task.x_0, us, 0.0)
    return sc(X[-1]) if np.isfinite(X).all() else np.inf
  def read(S, sm):
    X = np.array(S.cur.x); W = np.array(S.cur.w)
    th = lambda m: float(np.abs(np.asarray(cons(jp.asarray(X[:-1]), jp.asarray(W), jp.asarray(trans.contact_smoothing * m)))).max())
    tr = np.asarray(S.trace[:int(S.trace_n)])
    return dict(it=int(S.it), plan=sc(X[-1]), true=tg(W[:, :nu]), th_eps=th(sm), th_true=th(0.0),
                cfsum=float(W[:, nu:].sum()), lgmu=float(tr[-1][5]) if len(tr) else None), X, W, tr
  def run(ph, X0, W0, k):
    return lms.solver.solve(lms._params(ph), X0, W0, max_iter=k)
  Xh = np.tile(np.asarray(task.x_0), (N + 1, 1)); Wh = np.zeros((N, trans.nw))
  _X, _cf = law_roll(jp.asarray(task.x_0), jp.zeros((N, nu)), jp.asarray(trans.contact_smoothing * 1.0))
  X0 = np.asarray(_X); W0 = np.concatenate([np.zeros((N, nu)), np.asarray(_cf)], 1)   # R's start: rollout of zero controls, law forces
  row = dict(task=name, seed=seed, r0=tg(np.zeros((N, nu))), A=[], B={}, Ah=[],
             start_gap=float(np.abs(X0 - Xh).max()), cf0=float(np.abs(W0).max()))
  for k in (20, 40):
    d, _, _, _ = read(run(PH(1, mu0, 1e-2), Xh, Wh, k), 1)
    row['Ah'].append(d)
  print(seed, 'Ahold', [(d['it'], round(d['plan'], 4), round(d['true'], 4)) for d in row['Ah']], 'start gap', row['start_gap'], 'cf0', row['cf0'], flush=True)
  # A: continuous discovery solve, read at several iteration counts
  for k in (2, 5, 10, 15, 20, 30, 40, 60, 100):
    d, X, W, tr = read(run(PH(1, mu0, 1e-2), X0, W0, k), 1)
    row['A'].append(d)
    if k == 20: X20, W20 = X, W
    if k == 100: row['traceA'] = tr[:, [0, 3, 4, 5, 9]].tolist()
  print(seed, 'A', [(d['it'], round(d['plan'], 4), round(d['true'], 4), '%.1e' % d['th_eps'], '%.1e' % d['th_true']) for d in row['A']], flush=True)
  us20 = W20[:, :nu]
  def roll_start(sm):
    Xs, cfs = law_roll(jp.asarray(task.x_0), jp.asarray(us20), jp.asarray(trans.contact_smoothing * sm))
    return np.asarray(Xs), np.concatenate([us20, np.asarray(cfs)], 1)
  arms = dict(roll01=(0.1, roll_start(0.1)), roll1=(1.0, roll_start(1.0)), iter01=(0.1, (X20, W20)),
              roll001=(0.01, roll_start(0.01)))
  for nm, (sm, (Xs, Ws)) in arms.items():
    row['B'][nm] = []
    for k in (2, 5, 10, 20, 40):
      d, _, _, tr = read(run(PH(sm, 1e-3, 1e-4), Xs, Ws, k), sm)
      row['B'][nm].append(d)
    print(seed, 'B', nm, [(d['it'], round(d['plan'], 4), round(d['true'], 4), '%.1e' % d['th_eps']) for d in row['B'][nm]], flush=True)
  with open(out, 'a') as fo:
    fo.write(json.dumps(row) + '\n')
