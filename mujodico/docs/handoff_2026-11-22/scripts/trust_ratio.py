"""Pilot of "recipe T": ratio-tested excursions (multi-fidelity trust-region logic on top of LMS + IP-PAS).

Same ingredients as recipe R (c1_accept.py --disc-mode none --start hybrid --disc-mumin 1e-2 --qf-boost 10):
the incumbent is an exact true-law trajectory, every excursion starts from the rollout of the incumbent's
controls under the law at the current smoothing, the barrier settings are R's.  What changes is the control
logic, which is one test:

  follow the IP-PAS path from the retraction point while the true law keeps pace with the plan:
      every m iterations:  pred = plan goal decrease since the last check,  act = true-law goal decrease
      stop the excursion when  pred is significant and act < eta * pred      ("mistrust": the model is being exploited)
                         or    the plan has not moved for S checks             ("stall": the model has converged)
  then retract to the best true-law point seen and take ONE escalation step:
      smoothing x sigma  until the lowest level, then terminal weight x10 (at most twice).

No burst length, no accept/reject ladder moves, no k doubling/halving, no boost threshold.

The solver has no checkpoint output, so a checkpoint at j*m iterations is obtained by re-solving the same
start with max_iter = j*m (run with deterministic XLA ops so prefixes coincide).  Iterations are counted as a
checkpointing solver would spend them (the longest prefix); wall time here is NOT comparable.
usage: trust_ratio.py <Task> <a:b> <label> <out.jsonl> [--m 5] [--eta 0.25] [--tau 0.05] [--S 4] [--sigma 0.1]
       [--eps0 1] [--eps-min 0.001] [--budget 250] [--mu0 1e-3] [--kmax 100]"""
import os, sys, json, time, dataclasses
import numpy as np
import jax, jax.numpy as jp
H = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H + '/handoff_2026-11-22/scripts')
sys.path.insert(0, H + '/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
import hard_tasks  # noqa
from reloc_lms import LMS_KW

name, rng_, label, out = sys.argv[1:5]
args = sys.argv[5:]
opt = lambda k, d, f=float: f(args[args.index(k) + 1]) if k in args else d
m = opt('--m', 5, int); eta = opt('--eta', 0.25); tau = opt('--tau', 0.05); S_pat = opt('--S', 4, int)
sigma = opt('--sigma', 0.1); eps0 = opt('--eps0', 1.0); eps_min = opt('--eps-min', 1e-3)
budget = opt('--budget', 250, int); mu0 = opt('--mu0', 1e-3); kmax = opt('--kmax', 100, int)
stop_tol = opt('--stop-tol', 1e-3); max_boosts = opt('--boosts', 2, int)
eager = opt('--eager', 0.0)
guard = opt('--guard', 1, int)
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
  else:
    lms.update(task); truem.update(task)
  Qm = getattr(task, 'metric_Q', task.Q)
  sc = lambda x: float(util.state_cost(Qm, task.x_goal, x, task.quaternion_w_idxs)) if np.isfinite(x).all() else np.inf
  def tg(us):
    X, _ = truem.rollout(task.x_0, us, 0.0)
    return sc(X[-1]) if np.isfinite(X).all() else np.inf

  tic = time.perf_counter()
  u_inc = np.zeros((N, nu)); r_inc = tg(u_inc)
  eps = eps0; boosts = 0; found = False; used = 0; hist = []; its_ok = None
  p_base = trans.params
  while used < budget and r_inc > stop_tol:
    Xs, cfs = law_roll(jp.asarray(task.x_0), jp.asarray(u_inc), jp.asarray(trans.contact_smoothing * eps))
    Xs = np.asarray(Xs); Ws = np.concatenate([u_inc, np.asarray(cfs)], 1)
    if not np.isfinite(Xs).all():
      Xs = np.tile(np.asarray(task.x_0), (N + 1, 1)); Ws = np.concatenate([u_inc, np.zeros((N, ncf))], 1)
    ph = PH(eps, 1e-3, 1e-4) if found else PH(eps, mu0, 1e-2)
    trans.params = dataclasses.replace(p_base, Qf=p_base.Qf * 10.0 ** boosts) if boosts else p_base
    prm = lms._params(ph)
    trans.params = p_base
    p_prev, r_prev = sc(Xs[-1]), r_inc
    best = None; stalls = 0; reason = 'cap'; cps = []; it_last = 0
    for j in range(1, kmax // m + 1):
      if used + it_last >= budget:
        reason = 'budget'; break
      S = lms.solver.solve(prm, Xs, Ws, max_iter=j * m)
      it_last = int(S.it)
      W = np.array(S.cur.w); p = sc(np.array(S.cur.x)[-1]); r = tg(W[:, :nu])
      cps.append((it_last, p, r))
      if r < (best[0] if best else r_inc):
        best = (r, W[:, :nu].copy(), it_last)
      # p_prev, r_prev are the records so far in this excursion (plan goal, true-law goal)
      pred, act = p_prev - p, r_prev - r
      if r <= stop_tol:
        reason = 'done'; break
      if eager > 0 and eps > eps_min * 1.0001 and r < (1.0 - eager) * r_inc:
        reason = 'eager'; break        # a coarse level has done its job once the true law has clearly improved
      if pred > tau * p_prev:          # the plan set a new record: the true law must follow
        stalls = 0
        # Discovery guard: before any contact exists the plan leads the true law by construction (the lifted
        # force is there before the contact is), so the test only starts once the true law has responded.
        if act < eta * pred and (found or r_prev < r_inc or guard == 0):
          reason = 'mistrust'; break
      else:
        stalls += 1
        if stalls >= S_pat:
          reason = 'stall'; break
      p_prev, r_prev = min(p_prev, p), min(r_prev, r)
    used += max(it_last, 1)
    acc = best is not None
    if acc:
      r_inc, u_inc = best[0], best[1]; found = True
      if its_ok is None and r_inc < 0.01:
        its_ok = used
    hist.append(dict(eps=eps, boosts=boosts, reason=reason, acc=acc, it=it_last, it_best=best[2] if acc else None,
                     goal=r_inc, cps=cps))
    print('   ', {k_: v for k_, v in hist[-1].items() if k_ != 'cps'}, [(c[0], round(c[1], 4), round(c[2], 4)) for c in cps], flush=True)
    if reason in ('done', 'budget'):
      break
    # one escalation step: fidelity first, then terminal weight
    if eps > eps_min * 1.0001:
      eps = max(eps_min, eps * sigma)
    elif boosts < max_boosts:
      boosts += 1
    elif not acc:
      break      # nothing left to escalate and the excursion brought nothing
  t = time.perf_counter() - tic
  row = dict(task=name, label=label, seed=seed, true_goal=r_inc, true_ok=bool(r_inc < 0.01), it=used, its_ok=its_ok,
             n_exc=len(hist), time=t, hist=hist,
             cfg=dict(eager=eager, m=m, eta=eta, tau=tau, S=S_pat, sigma=sigma, eps0=eps0, eps_min=eps_min, budget=budget, mu0=mu0, kmax=kmax))
  print(json.dumps({k_: v for k_, v in row.items() if k_ != 'hist'}), flush=True)
  with open(out, 'a') as fo:
    fo.write(json.dumps(row) + '\n')
