"""Recipe T on the resumable solve (HANDOFF_trust_ratio.md sections 4.1-4.5, E3-E13).

trust_ratio.py with the prefix emulation replaced by ippas_resume.Resumable: one IP-PAS run per excursion,
paused every m iterations for the test.  Checkpoint j of an excursion is after j*m + 1 steps (as the
pilot's solve(max_iter=j*m)), so rows are comparable with t_fh.jsonl under deterministic ops; a checkpoint
that falls inside a restoration phase is taken when the restoration hands back.

Wall time is measured and split: solver (resumed chunks, synchronized), true rollouts, retractions, rest.
Plan goal and true goal are evaluated on the device (one scalar transfer each).

Flags (defaults = the pilot's T):
  --m 5 --eta 0.25 --tau 0.05 --S 4 --sigma 0.1 --eps0 1 --eps-min 0.001 --budget 250 --mu0 1e-3 --kmax 100
  --stop-tol 1e-3 --boosts 2 --guard 1 --eager 0
  --off 1            checkpoint after j*m + off steps
  --m-top m          cadence at levels above eps-min (default: m)
  --lazy 0|1         C3: true rollout only at checkpoints where the plan set a record (and at the
                     excursion's last checkpoint)
  --hess-after a,b,c dynamics-curvature weights after the first improvement (B1; default 1,0,0)
  --hess-min a,b,c   same but only at eps-min
  --post-ok K        A5: at most K more excursions once the incumbent is < 0.01 (default: unlimited)
  --project off|switch|on   E7: TVLQR feedback retraction (switch: one-way after two first-record
                     mistrust ends at eps-min)
  --goal boost|mult  E8: escalation after eps-min is Qf x10 (boost) or a goal shift by the plan's
                     terminal error (mult)
  --up 0|1           F5: one upward move after a stall without improvement below the best level
usage: trust_ratio_rs.py <Task> <a:b> <label> <out.jsonl> [flags]"""
import os, sys, json, time, dataclasses
import numpy as np
import jax, jax.numpy as jp
H = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H + '/handoff_2026-11-22/scripts')
sys.path.insert(0, H + '/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas
import hard_tasks  # noqa
from reloc_lms import LMS_KW
from ippas_resume import Resumable

name, rng_, label, out = sys.argv[1:5]
args = sys.argv[5:]
opt = lambda k, d, f=float: f(args[args.index(k) + 1]) if k in args else d
m = opt('--m', 5, int); eta = opt('--eta', 0.25); tau = opt('--tau', 0.05); S_pat = opt('--S', 4, int)
sigma = opt('--sigma', 0.1); eps0 = opt('--eps0', 1.0); eps_min = opt('--eps-min', 1e-3)
budget = opt('--budget', 250, int); mu0 = opt('--mu0', 1e-3); kmax = opt('--kmax', 100, int)
stop_tol = opt('--stop-tol', 1e-3); max_boosts = opt('--boosts', 2, int)
eager = opt('--eager', 0.0); guard = opt('--guard', 1, int); off = opt('--off', 1, int)
m_top = opt('--m-top', m, int); lazy = opt('--lazy', 0, int)
hv = lambda s: [float(v) for v in s.split(',')]
hess_after = opt('--hess-after', [1, 0, 0], hv); hess_min = opt('--hess-min', None, hv)
post_ok = opt('--post-ok', 10 ** 9, int); project = opt('--project', 'off', str); goal_mode = opt('--goal', 'boost', str)
up = opt('--up', 0, int)
roll_cpu = opt('--roll-cpu', 0, int)   # true rollouts, retractions and TVLQR on the CPU device (bit-identical, ~10x faster)
GPU = jax.devices()[0]; RD = jax.devices('cpu')[0] if roll_cpu else GPU
toR = lambda a_: jax.device_put(a_, RD); toS = lambda a_: jax.device_put(a_, GPU)
a, b = (int(v) for v in rng_.split(':'))
PH = lambda sm, mi, mm, hs=(1, 0, 0): dict(smoothing=sm, iters=100, hess=list(hs), mu_init=mi, mu_min=mm)
cfg = dict(m=m, eta=eta, tau=tau, S=S_pat, sigma=sigma, eps0=eps0, eps_min=eps_min, budget=budget, mu0=mu0,
           kmax=kmax, stop_tol=stop_tol, boosts=max_boosts, eager=eager, guard=guard, off=off, m_top=m_top,
           lazy=lazy, hess_after=hess_after, hess_min=hess_min, post_ok=post_ok, project=project,
           goal=goal_mode, up=up, roll_cpu=roll_cpu)
blk = lambda t: jax.block_until_ready(t)
lms = None
for seed in range(a, b):
  task = make_task(name, seed)
  if lms is None:
    lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[PH(1, mu0, 1e-2)], max_iter=100, **LMS_KW)
    trans = lms.transcription
    nu = task.nu; N = task.horizon; ncf = trans.nw - nu
    truem = IppasLiftedMultipleShooting(task)
    RS = Resumable(lms.solver)
    qidx = list(task.quaternion_w_idxs)
    def _law_roll(x0, us, eps):
      def step(x, u):
        cf = -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)
        return trans.dynamics(x, jp.concatenate([u, cf])), (x, cf)
      xN, (X, cfs) = jax.lax.scan(step, x0, us)
      return jp.concatenate([X, xN[None]]), cfs
    @jax.jit
    def retract(x0, us, eps):
      X, cfs = _law_roll(x0, us, eps)
      ok = jp.all(jp.isfinite(X))
      Xh = jp.tile(x0, (N + 1, 1))
      return jp.where(ok, X, Xh), jp.concatenate([us, jp.where(ok, cfs, 0.0)], 1)
    _sc = lambda Q, g, x: jp.where(jp.all(jp.isfinite(x)), util.state_cost(Q, g, x, qidx), jp.inf)
    plan_goal = jax.jit(lambda Q, g, X: _sc(Q, g, X[-1]))
    truem.rollout(task.x_0, np.zeros((N, nu)), 0.0)    # builds truem._rollout
    _troll = truem._rollout
    @jax.jit
    def true_eval(Q, g, x0, us):
      X, cfs = _troll(x0, us, jp.asarray(0.0))
      return _sc(Q, g, X[-1]), X
    law_forces = jax.jit(jax.vmap(lambda x, u, eps: -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps), in_axes=(0, 0, None)))
    if project != 'off':
      def _g_plan(x, u, eps):
        cf = -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)
        return trans.dynamics(x, jp.concatenate([u, cf]))
      jac_fn = jax.jit(jax.vmap(jax.jacfwd(_g_plan, argnums=(0, 1)), in_axes=(0, 0, None)))
      _true_step = truem.transcription.true_step
      ulb, uub = (np.asarray(b_, float) for b_ in task.u_bounds) if task.u_bounds is not None else (np.full(nu, -np.inf), np.full(nu, np.inf))
      @jax.jit
      def closed_loop(xs_, us_, K_):
        def body(x, k):
          u = jp.clip(us_[k] + K_[k] @ (x - xs_[k]), ulb, uub)
          xn, _ = _true_step(x, u, jp.asarray(0.0))
          return xn, (xn, u)
        _, (X_, U_) = jax.lax.scan(body, xs_[0], jp.arange(us_.shape[0]))
        return jp.concatenate([xs_[:1], X_]), U_
      def lqr_project(xs_, us_, sm_):
        A_, B_ = (np.asarray(a_) for a_ in jac_fn(toR(jp.asarray(xs_[:-1])), toR(jp.asarray(us_)), toR(jp.asarray(trans.contact_smoothing * sm_))))
        n_ = xs_.shape[1]; nq_ = task.model.nq
        Qd = np.diag(np.r_[np.ones(nq_), 0.1 * np.ones(n_ - nq_)]); Rr = 1e-2 * np.eye(nu)
        P = 10 * Qd; K_ = np.zeros((len(us_), nu, n_))
        for kk in range(len(us_) - 1, -1, -1):
          Sm = Rr + B_[kk].T @ P @ B_[kk]
          K_[kk] = -np.linalg.solve(Sm, B_[kk].T @ P @ A_[kk])
          P = Qd + A_[kk].T @ P @ (A_[kk] + B_[kk] @ K_[kk]); P = 0.5 * (P + P.T)
        X_, U_ = closed_loop(toR(jp.asarray(xs_)), toR(jp.asarray(us_)), toR(jp.asarray(K_)))
        return X_, U_
  else:
    lms.update(task); truem.update(task)
  Qm = jp.asarray(getattr(task, 'metric_Q', task.Q)); g0 = jp.asarray(task.x_goal); x0 = jp.asarray(task.x_0)
  QmR, g0R, x0R = toR(Qm), toR(g0), toR(x0)
  Qmask = np.asarray(np.diag(np.asarray(task.Qf)) > 0)
  for qi in qidx:
    Qmask[qi:qi + 4] = False
  T = dict(solve=0.0, true=0.0, retr=0.0, lqr=0.0, n_true=0, n_chunk=0)
  def tg(us):
    t0 = time.perf_counter(); r, X = true_eval(QmR, g0R, x0R, toR(us)); r = float(r)
    T['true'] += time.perf_counter() - t0; T['n_true'] += 1
    return r, X

  tic = time.perf_counter()
  u_inc = toR(jp.zeros((N, nu))); r_inc, X_inc = tg(u_inc)
  eps = eps0; boosts = 0; found = False; used = 0; hist = []; its_ok = None; t_ok = None
  p_base = trans.params; gshift = np.zeros_like(np.asarray(task.x_goal)); n_mult = 0
  proj_on = project == 'on'; first_mis = 0; exc_after_ok = 0
  best_level = None; went_up = False
  while used < budget and r_inc > stop_tol:
    t0 = time.perf_counter()
    eps_j = toR(jp.asarray(trans.contact_smoothing * eps)); u_inc = toR(u_inc)
    if proj_on and bool(jp.all(jp.isfinite(X_inc))):
      Xs = toR(X_inc); Ws = jp.concatenate([u_inc, law_forces(Xs[:-1], u_inc, eps_j)], 1)
    else:
      Xs, Ws = retract(x0R, u_inc, eps_j)
    P_rec = float(plan_goal(QmR, g0R, Xs))
    Xs, Ws = toS(Xs), toS(Ws)
    blk(Ws); T['retr'] += time.perf_counter() - t0
    at_min = eps <= eps_min * 1.0001
    hs = (1, 0, 0)
    if found:
      hs = hess_after
      if hess_min is not None and at_min:
        hs = hess_min
    ph = PH(eps, 1e-3, 1e-4, hs) if found else PH(eps, mu0, 1e-2, hs)
    rep = {}
    if boosts:
      rep['Qf'] = p_base.Qf * 10.0 ** boosts
    if n_mult:
      rep['x_goal'] = p_base.x_goal - jp.asarray(gshift)
    trans.params = dataclasses.replace(p_base, **rep) if rep else p_base
    prm = lms._params(ph)
    trans.params = p_base
    mm = m if at_min else m_top
    R_rec = r_inc
    best = None; stalls = 0; reason = 'cap'; cps = []; it_last = 0; S = None; plan_best_x = None
    rec_cps = 0; resto_cps = 0
    j = 0
    while True:
      j += 1
      ce = j * mm + off
      if used + it_last >= budget:
        reason = 'budget'; break
      t0 = time.perf_counter()
      S = RS.start(prm, Xs, Ws, ce, max_iter=kmax) if S is None else RS.resume(prm, S, ce)
      it_last = int(S.it); T['solve'] += time.perf_counter() - t0; T['n_chunk'] += 1
      paused = RS.paused(S)
      resto_cps += int(S.mode) == 1
      p = float(plan_goal(Qm, g0, S.cur.x))
      rec = P_rec - p > tau * P_rec
      need_r = (not lazy) or rec or (not paused)
      r = None
      if need_r:
        W = toR(S.cur.w[:, :nu])
        r, Xr = tg(W)
        if project != 'off' and proj_on:
          t0 = time.perf_counter()
          Xp, Up = lqr_project(np.asarray(S.cur.x), np.asarray(W), eps)
          rp, Xp2 = tg(Up); T['lqr'] += time.perf_counter() - t0
          Up = toR(Up)
          if rp < r:
            r, W, Xr = rp, Up, Xp2
        if r < (best[0] if best else r_inc):
          best = (r, W, it_last, Xr)
      cps.append((it_last, p, r))
      if r is not None and r <= stop_tol:
        reason = 'done'; break
      if r is not None and eager > 0 and not at_min and r < (1.0 - eager) * r_inc:
        reason = 'eager'; break
      if rec:
        stalls = 0; rec_cps += 1
        if (R_rec - r) < eta * (P_rec - p) and (found or R_rec < r_inc or guard == 0):
          reason = 'mistrust'; break
      else:
        stalls += 1
        if stalls >= S_pat:
          reason = 'stall'; break
      if not paused:
        reason = 'solver:' + ippas.STATUS_NAMES.get(int(S.status), str(int(S.status))); break
      P_rec = min(P_rec, p)
      if r is not None:
        R_rec = min(R_rec, r)
      plan_best_x = S.cur.x
    used += max(it_last, 1)
    acc = best is not None
    level_was = eps
    if acc:
      r_inc, u_inc, X_inc = best[0], best[1], best[3]; found = True
      best_level = eps if best_level is None else max(best_level, eps)
      if its_ok is None and r_inc < 0.01:
        its_ok = used; t_ok = time.perf_counter() - tic
    if r_inc < 0.01:
      exc_after_ok += 1
    hist.append(dict(eps=eps, boosts=boosts, mult=n_mult, reason=reason, acc=acc, it=it_last,
                     it_best=best[2] if acc else None, goal=r_inc, proj=proj_on, hess=list(hs), resto_cps=resto_cps,
                     cps=cps))
    print('   ', {k_: v for k_, v in hist[-1].items() if k_ != 'cps'},
          [(c[0], round(c[1], 4), None if c[2] is None else round(c[2], 4)) for c in cps], flush=True)
    if reason in ('done', 'budget'):
      break
    if r_inc < 0.01 and exc_after_ok > post_ok:
      break
    # E7 switch: excursions at eps-min that end in mistrust at their first plan record, twice in a row
    if project == 'switch' and not proj_on:
      first_mis = first_mis + 1 if (at_min and reason == 'mistrust' and rec_cps == 1) else 0
      if first_mis >= 2:
        proj_on = True
        hist[-1]['switch'] = True
    # F5: one upward move after a stall without improvement below the best improving level
    if up and not acc and reason == 'stall' and not went_up and best_level is not None and eps < best_level:
      eps = best_level; went_up = True
      continue
    # one escalation step: fidelity first, then terminal weight (or goal shift)
    if not at_min:
      eps = max(eps_min, eps * sigma)
    elif goal_mode == 'mult' and reason == 'stall' and r_inc > stop_tol and n_mult < 5 and S is not None:
      xNp = np.asarray(S.cur.x)[-1]; e = xNp - np.asarray(task.x_goal)
      # shift the solver's goal by the plan's own miss w.r.t. the task goal (accumulated)
      gshift = gshift + np.where(Qmask, e, 0.0)
      n_mult += 1
      hist[-1]['e_plan'] = float(np.linalg.norm(np.where(Qmask, e, 0.0)))
      hist[-1]['gshift'] = float(np.linalg.norm(gshift))
    elif goal_mode == 'boost' and boosts < max_boosts:
      boosts += 1
    elif not acc:
      break
  t = time.perf_counter() - tic
  r_gpu = float(true_eval(jax.device_put(Qm, GPU), jax.device_put(g0, GPU), jax.device_put(x0, GPU), toS(u_inc))[0]) if roll_cpu else r_inc
  T = {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in T.items()}
  row = dict(task=name, label=label, seed=seed, true_goal=r_inc, true_ok=bool(r_inc < 0.01), it=used,
             its_ok=its_ok, t_ok=t_ok, true_goal_gpu=r_gpu, true_ok_gpu=bool(r_gpu < 0.01), n_exc=len(hist), time=t, timing=T, hist=hist, cfg=cfg,
             max_smoothing=max(h['eps'] for h in hist) if hist else eps0)
  print(json.dumps({k_: v for k_, v in row.items() if k_ not in ('hist', 'cfg')}), flush=True)
  with open(out, 'a') as fo:
    fo.write(json.dumps(row) + '\n')
  if os.environ.get('SAVE_DIR'):
    os.makedirs(os.environ['SAVE_DIR'], exist_ok=True)
    np.savez(f"{os.environ['SAVE_DIR']}/{label}_{name}_{seed}.npz", us=np.asarray(u_inc))
