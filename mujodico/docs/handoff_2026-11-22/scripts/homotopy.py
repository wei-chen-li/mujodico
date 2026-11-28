"""One-solve homotopy: contact smoothing tied to the barrier parameter (prototype "H").

Story: the smoothed contact law is a barrier relaxation of contact complementarity, so give it the same
homotopy parameter as the NLP barrier.  Inside ONE IP-PAS solve on the lifted NLP, every pass uses

    sigma(mu) = clip(sig_hi * (mu / mu_hi) ** p, sig_lo, sig_hi)

(mu of the original problem; during restoration the original mu).  When the Fiacco-McCormick rule cuts mu
(the barrier subproblem is solved to 10 mu), the smoothing sharpens with it; the filter is rebuilt and the
model relinearized.  No bursts, no acceptance test, no ladder, no discovery/post barrier switch.

The true law is used only to READ OUT the iterate every m iterations: the open-loop true rollout of the
current controls (optionally also its TVLQR closed-loop rollout, --readout lqr).  The best read-out is
returned (an exact true-law trajectory); the solve stops when it is below --stop-tol or at --budget.

Flags: --sig-hi 1 --mu-hi 1e-2 --p 1 --sig-lo 1e-3 --mu-min 1e-9 --mu-init (default mu-hi) --budget 250 --m 5
       --stop-tol 3e-3 --qf 1 (terminal weight multiplier for the whole solve) --readout open|lqr
       --start roll|hold  --retract-on-mu 0|1 (restart from the rollout of the best read-out at each mu cut)
usage: homotopy.py <Task> <a:b> <label> <out.jsonl> [flags]"""
import os, sys, json, time, dataclasses
import numpy as np
import jax, jax.numpy as jp
jnp = jp
H_ = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H_ + '/handoff_2026-11-22/scripts')
sys.path.insert(0, H_ + '/handoff_2026-11-14/followup/scripts')
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas
from mujodico.trajopt._src.fatrop_ref.ippas import (CONTINUE, USER_STOP, P_NONE, P_INIT, P_SOFT, P_CHECK,
                                                    _bcond, _scond, _sswitch, _swhile, _linf)
import hard_tasks  # noqa
from reloc_lms import LMS_KW
from ippas_resume import Resumable


class HomotopyIpPas(Resumable):
  """Resumable loop whose contact smoothing follows the barrier parameter (params['hom'])."""

  def _peff(self, params, S_):
    mu = jnp.where(S_.mode == 1, S_.refs.orig_it.mu, S_.cur.mu)
    h = params['hom']   # [sig_hi, mu_hi, p, sig_lo, base_smoothing]
    sig = jnp.clip(h[0] * (mu / h[1]) ** h[2], h[3], h[0])
    return dict(params, contact_smoothing=h[4] * sig), mu

  def _loop_impl(self, params, S, chunk_end):
    sv = self.sv

    def at_pause(S_):
      return (S_.status == CONTINUE) & (S_.pending == P_NONE) & ~S_.need_lin & (S_.it >= chunk_end)

    def cond(S_):
      return (((S_.status == CONTINUE) | (S_.pending != P_NONE)) & (S_.it < 3 * S_.max_iter + 10) &
              ~at_pause(S_))

    def body(S_):
      prm, mu0 = self._peff(params, S_)
      lin = _bcond(S_.need_lin, lambda: sv._linearize(S_.cur, prm), lambda: S_.lin)
      fresh = S_.need_lin & (S_.mode == 0)
      S_ = S_._replace(lin=lin, need_lin=jnp.asarray(False),
                       stats=S_.stats.at[2].add(S_.need_lin.astype(jnp.int64)))
      S_ = sv._best_update(S_, lin.obj, lin.c, lin.graw, fresh, prm)

      def check(q):
        return _scond(q.mode == 1, sv._check_resto, sv._check_orig, q)

      def soft_then_check(q):
        q = sv._finish_soft(q)
        return _scond(q.pending == P_CHECK, check, lambda r: r, q)

      phase = jnp.where(S_.pending == P_INIT, 0,
                        jnp.where(S_.pending == P_SOFT, 1, jnp.where(S_.pending == P_CHECK, 2, 3)))
      S_ = _sswitch(phase, [sv._init_phase, soft_then_check, check, lambda q: q], S_)
      S_ = _scond((S_.status == CONTINUE) & (S_.pending == P_NONE) & ~S_.need_lin & ~at_pause(S_),
                  lambda q: sv._iteration(q, prm), lambda q: q, S_)
      # the barrier subproblem changed: the model changes with it (relinearize, rebuild the filter)
      _, mu1 = self._peff(params, S_)
      changed = (mu1 != mu0) & (S_.mode == 0)
      fresh_ls = sv._ls_reset(jnp.float64)
      S_ = S_._replace(need_lin=S_.need_lin | changed,
                       orig=S_.orig._replace(ls=jax.tree.map(lambda a, b: jnp.where(changed, a, b), fresh_ls,
                                                             S_.orig.ls)))
      return S_

    return _swhile(cond, body, S)

  def _project_impl(self, params, S, X, W):
    """Exact feasibility restoration by simulation: replace the primal iterate by the simulated
    trajectory (X, W) (dynamics and contact consistency hold exactly at the current smoothing), re-seat the
    slacks in the interior, keep the multipliers and mu, rebuild the filter, relinearize."""
    sv = self.sv
    prm, _ = self._peff(params, S)
    vals = sv._values(X, W, S.cur.s, prm)
    s_new = sv._init_slacks(vals[2])
    cur = S.cur._replace(x=X, w=W, s=s_new)
    return S._replace(cur=cur, need_lin=jnp.asarray(True), pending=jnp.asarray(P_NONE),
                      orig=S.orig._replace(ls=sv._ls_reset(jnp.float64)))

  def project(self, params, S, X, W):
    if not hasattr(self, '_proj'):
      self._proj = jax.jit(self._project_impl)
    return self._proj(params, S, X, W)


if __name__ == '__main__':
  name, rng_, label, out = sys.argv[1:5]
  args = sys.argv[5:]
  opt = lambda k, d, f=float: f(args[args.index(k) + 1]) if k in args else d
  sig_hi = opt('--sig-hi', 1.0); mu_hi = opt('--mu-hi', 1e-2); pw = opt('--p', 1.0); sig_lo = opt('--sig-lo', 1e-3)
  mu_min = opt('--mu-min', 1e-9); mu_init = opt('--mu-init', mu_hi); budget = opt('--budget', 250, int)
  m = opt('--m', 5, int); stop_tol = opt('--stop-tol', 3e-3); qf = opt('--qf', 1.0)
  readout = opt('--readout', 'open', str); start_mode = opt('--start', 'roll', str)
  retract_on_mu = opt('--retract-on-mu', 0, int)
  proj_every = opt('--proj-every', 0, int)        # in-place projection (simulation restoration) every k iterations
  proj_src = opt('--proj-src', 'cur', str)        # cur: simulate the iterate's controls; best: the best read-out's
  proj_if = opt('--proj-if', 'always', str)
  tmax_fact = opt('--theta-max-fact', 1e4)           # filter's infeasibility ceiling (IP-PAS default 1e4)       # always | better (only if the simulated controls beat the last projection, true law)
  cfg = dict(sig_hi=sig_hi, mu_hi=mu_hi, p=pw, sig_lo=sig_lo, mu_min=mu_min, mu_init=mu_init, budget=budget, m=m,
             stop_tol=stop_tol, qf=qf, readout=readout, start=start_mode, retract_on_mu=retract_on_mu,
             proj_every=proj_every, proj_src=proj_src, proj_if=proj_if, theta_max_fact=tmax_fact)
  a, b = (int(v) for v in rng_.split(':'))
  CPU = jax.devices('cpu')[0]; GPU = jax.devices()[0]
  toC = lambda a_: jax.device_put(a_, CPU); toG = lambda a_: jax.device_put(a_, GPU)
  lms = None
  for seed in range(a, b):
    task = make_task(name, seed)
    if lms is None:
      PH0 = dict(smoothing=sig_hi, iters=100, hess=[1, 0, 0], mu_init=mu_init, mu_min=mu_min)
      lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[PH0], max_iter=budget + 5, **LMS_KW)
      trans = lms.transcription
      nu = task.nu; N = task.horizon; ncf = trans.nw - nu
      truem = IppasLiftedMultipleShooting(task)
      if tmax_fact != lms.solver.opt.theta_max_fact:
        lms.solver.opt = dataclasses.replace(lms.solver.opt, theta_max_fact=tmax_fact)
      HS = HomotopyIpPas(lms.solver)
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
        return jp.where(ok, X, jp.tile(x0, (N + 1, 1))), jp.concatenate([us, jp.where(ok, cfs, 0.0)], 1)
      _sc = lambda Q, g, x: jp.where(jp.all(jp.isfinite(x)), util.state_cost(Q, g, x, qidx), jp.inf)
      plan_goal = jax.jit(lambda Q, g, X: _sc(Q, g, X[-1]))
      truem.rollout(task.x_0, np.zeros((N, nu)), 0.0)
      _troll = truem._rollout
      @jax.jit
      def true_eval(Q, g, x0, us):
        X, _ = _troll(x0, us, jp.asarray(0.0))
        return _sc(Q, g, X[-1]), X
      @jax.jit
      def diag(S):
        c = S.lin.c
        return jp.stack([S.cur.mu, jp.where(S.mode == 1, S.refs.orig_it.mu, S.cur.mu), _linf(c.cd), _linf(c.ch),
                         S.lin.obj, S.info.alpha_pr, S.mode.astype(jp.float64), S.n_resto.astype(jp.float64)])
      if readout == 'lqr':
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
        def lqr_project(xs_, us_, eps_):
          A_, B_ = (np.asarray(a_) for a_ in jac_fn(toC(jp.asarray(xs_[:-1])), toC(jp.asarray(us_)), toC(jp.asarray(eps_))))
          n_ = xs_.shape[1]; nq_ = task.model.nq
          Qd = np.diag(np.r_[np.ones(nq_), 0.1 * np.ones(n_ - nq_)]); Rr = 1e-2 * np.eye(nu)
          P = 10 * Qd; K_ = np.zeros((len(us_), nu, n_))
          for kk in range(len(us_) - 1, -1, -1):
            Sm = Rr + B_[kk].T @ P @ B_[kk]
            K_[kk] = -np.linalg.solve(Sm, B_[kk].T @ P @ A_[kk])
            P = Qd + A_[kk].T @ P @ (A_[kk] + B_[kk] @ K_[kk]); P = 0.5 * (P + P.T)
          return closed_loop(toC(jp.asarray(xs_)), toC(jp.asarray(us_)), toC(jp.asarray(K_)))
    else:
      lms.update(task); truem.update(task)
    Qm = jp.asarray(getattr(task, 'metric_Q', task.Q)); g0 = jp.asarray(task.x_goal); x0 = jp.asarray(task.x_0)
    QmC, g0C, x0C = toC(Qm), toC(g0), toC(x0)
    base = float(trans.contact_smoothing)
    T = dict(solve=0.0, true=0.0, retr=0.0, lqr=0.0)
    def tg(us):
      t0 = time.perf_counter(); r, X = true_eval(QmC, g0C, x0C, toC(us)); r = float(r); T['true'] += time.perf_counter() - t0
      return r, X
    tic = time.perf_counter()
    p_base = trans.params
    trans.params = dataclasses.replace(p_base, Qf=p_base.Qf * qf) if qf != 1.0 else p_base
    prm = lms._params(dict(smoothing=sig_hi, iters=100, hess=[1, 0, 0], mu_init=mu_init, mu_min=mu_min))
    trans.params = p_base
    prm['hom'] = jp.asarray([sig_hi, mu_hi, pw, sig_lo, base])
    sig_of = lambda mu: float(np.clip(sig_hi * (mu / mu_hi) ** pw, sig_lo, sig_hi))
    u0 = jp.zeros((N, nu))
    r_best, _ = tg(u0); u_best = u0; it_best = 0; its_ok = None; t_ok = None
    t0 = time.perf_counter()
    if start_mode == 'roll':
      Xs, Ws = retract(x0C, toC(u0), toC(jp.asarray(base * sig_of(mu_init))))
      Xs, Ws = toG(Xs), toG(Ws)
    else:
      Xs = jp.tile(x0, (N + 1, 1)); Ws = jp.zeros((N, trans.nw))
    T['retr'] += time.perf_counter() - t0
    trace = []; S = None; j = 0; reason = 'budget'; n_retract = 0; mu_prev = None; it_off = 0
    n_proj = 0; r_lastproj = np.inf; last_proj_it = 0
    while True:
      j += 1
      t0 = time.perf_counter()
      S = HS.start(prm, Xs, Ws, j * m, max_iter=budget - it_off) if S is None else HS.resume(prm, S, j * m)
      it = it_off + int(S.it); T['solve'] += time.perf_counter() - t0
      d = np.asarray(diag(S)); mu_o = float(d[1])
      W = S.cur.w[:, :nu]
      p = float(plan_goal(Qm, g0, S.cur.x))
      r, _ = tg(W)
      rl = None
      if readout == 'lqr':
        t0 = time.perf_counter()
        Xp, Up = lqr_project(np.asarray(S.cur.x), np.asarray(W), base * sig_of(mu_o))
        rl, _ = tg(Up); T['lqr'] += time.perf_counter() - t0
      cand = [(r, W)] + ([(rl, Up)] if rl is not None else [])
      for rc, Uc in cand:
        if rc < r_best:
          r_best, u_best, it_best = rc, Uc, it
      if its_ok is None and r_best < 0.01:
        its_ok = it; t_ok = time.perf_counter() - tic
      trace.append(dict(it=it, mu=float(d[0]), mu_orig=mu_o, sig=sig_of(mu_o), dyn=float(d[2]), cons=float(d[3]),
                        obj=float(d[4]), alpha=float(d[5]), mode=int(d[6]), n_resto=int(d[7]), plan=p, true=r,
                        true_lqr=rl, best=r_best))
      if r_best <= stop_tol:
        reason = 'done'; break
      if not HS.paused(S):
        reason = 'solver:' + ippas.STATUS_NAMES.get(int(S.status), str(int(S.status))); break
      if it >= budget:
        break
      if retract_on_mu and mu_prev is not None and mu_o < mu_prev and int(d[6]) == 0 and budget - it > m:
        # re-center on the true-feasible manifold of the sharper model: restart from the best read-out's rollout
        t0 = time.perf_counter()
        Xs, Ws = retract(x0C, toC(u_best), toC(jp.asarray(base * sig_of(mu_o))))
        Xs, Ws = toG(Xs), toG(Ws); T['retr'] += time.perf_counter() - t0
        prm = dict(prm, mu_init=jp.asarray(mu_o))
        S = None; n_retract += 1; j = 0; it_off = it
      mu_prev = mu_o
      if proj_every and int(d[6]) == 0 and it - last_proj_it >= proj_every:
        src_r, src_u = (r, W) if proj_src == 'cur' else (r_best, u_best)
        if proj_if == 'always' or src_r < r_lastproj:
          t0 = time.perf_counter()
          Xp_, Wp_ = retract(x0C, toC(src_u), toC(jp.asarray(base * sig_of(mu_o))))
          S = HS.project(prm, S, toG(Xp_), toG(Wp_)); T['retr'] += time.perf_counter() - t0
          n_proj += 1; r_lastproj = src_r; trace[-1]['proj'] = True
        last_proj_it = it
    t = time.perf_counter() - tic
    row = dict(task=name, label=label, seed=seed, true_goal=r_best, true_ok=bool(r_best < 0.01), it=int(trace[-1]['it']),
               its_ok=its_ok, t_ok=t_ok, it_best=it_best, reason=reason, time=t,
               timing={k_: round(v, 3) for k_, v in T.items()}, n_retract=n_retract, n_proj=n_proj, trace=trace, cfg=cfg,
               max_smoothing=sig_hi)
    print(json.dumps({k_: v for k_, v in row.items() if k_ not in ('trace', 'cfg')}), flush=True)
    print('   ', [(q['it'], f"{q['mu_orig']:.0e}", round(q['sig'], 4), round(q['plan'], 4), round(q['true'], 4), q['mode']) for q in trace], flush=True)
    with open(out, 'a') as fo:
      fo.write(json.dumps(row) + '\n')
