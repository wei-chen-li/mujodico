"""PIP: one interior-point solve with model management (multi-fidelity trust-region view of recipe R).

One IP-PAS solve on the lifted, smoothed NLP (the surrogate) runs throughout; its duals and barrier persist.
Every m iterations its controls are read out under the true law (CPU rollout).  Three rules, no bursts:

  accept   a read-out that beats the incumbent's true goal r* becomes the incumbent
           (--proj-acc 1: and the iterate is projected onto the surrogate's feasible set by simulating it)
  fidelity the surrogate must be accurate where we are: with J_s(u*) the goal of the smoothed simulation of
           the incumbent's controls, while |J_s(u*) - r*| > kappa * r* sharpen sigma by 10 (in place:
           relinearize, rebuild the filter, project u*)                        [Alexandrov et al. 1998;
           inexact-evaluation trust regions: model error <= kappa * achievable decrease]
  stall    no acceptance for --stall iterations: project the incumbent (exact restoration by simulation) and
           escalate (sigma / 10, then terminal weight x10, at most --boosts times); nothing left: stop

Stop when r* <= --stop-tol, or after --post-ok accepted read-outs below 0.01, or at --budget iterations.
usage: pip.py <Task> <a:b> <label> <out.jsonl> [--m 5] [--kappa 0.25] [--stall 20] [--sig0 1] [--sig-min 1e-3]
       [--mu 1e-3] [--mu-min 1e-3] [--qf 1] [--boosts 2] [--proj-acc 0|1] [--budget 250] [--stop-tol 3e-3] [--post-ok 0]"""
import os, sys, json, time, dataclasses
import numpy as np
import jax, jax.numpy as jp
H_ = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H_ + '/handoff_2026-11-22/scripts')
sys.path.insert(0, H_ + '/handoff_2026-11-14/followup/scripts')
if '--face-ff' in sys.argv:   # planning-only per-face far-field contact candidates (trajopt/_src/face_ff.py)
  from mujodico.trajopt._src import transcriptions as _trx_ff
  _trx_ff.FACE_FF = dict(weight=float(sys.argv[sys.argv.index('--face-ff') + 1]))
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from mujodico.trajopt._src.fatrop_ref import ippas
from mujodico.trajopt._src.fatrop_ref.ippas import _linf
import hard_tasks  # noqa
import extra_tasks  # noqa
from reloc_lms import LMS_KW
from homotopy import HomotopyIpPas

name, rng_, label, out = sys.argv[1:5]
args = sys.argv[5:]
opt = lambda k, d, f=float: f(args[args.index(k) + 1]) if k in args else d
m = opt('--m', 5, int); kappa = opt('--kappa', 0.25); stall = opt('--stall', 20, int)
sig0 = opt('--sig0', 1.0); sig_min = opt('--sig-min', 1e-3); mu = opt('--mu', 1e-3); mu_min = opt('--mu-min', 1e-3)
qf0 = opt('--qf', 1.0); max_boosts = opt('--boosts', 2, int); proj_acc = opt('--proj-acc', 1, int)
budget = opt('--budget', 250, int); stop_tol = opt('--stop-tol', 3e-3); post_ok = opt('--post-ok', 0, int)
project_lqr = opt('--readout', 'open', str)
fid = opt('--fid', 'smooth', str)
fid_on = opt('--fid-on', 'accept', str)
mistrust = opt('--mistrust', 0, int); tau = opt('--tau', 0.05); eta = opt('--eta', 0.25); dwell = opt('--dwell', 0, int)
post_it = opt('--post-it', 0, int)
proj_true = opt('--proj-true', 0, int)
gn_after = opt('--gn-after', 0, int)
widen = opt('--widen', 0, int)            # model change before contact is made: raise the barrier, then the smoothing
restart_exh = opt('--restart-exh', 0, int)   # when the model ladder is exhausted: fresh IP solve from the incumbent   # Gauss-Newton dynamics (no curvature) after the first model change   # project the incumbent's TRUE-law states (with smoothed-law forces)
init_plan = opt('--init-plan', None, str)   # npz with xs, us, cs: start the IP from this lifted plan
async_ = opt('--async', 0, int)   # overlap the CPU read-out with the next GPU chunk   # stop this many iterations after the first r* < 0.01   # accept: check model accuracy at every new incumbent; stall: only when progress stalls   # smooth: model error = smoothing error (planning law at sig vs sig-min); true: vs true law   # open | lqr (also read out the TVLQR closed-loop rollout)
cfg = dict(m=m, kappa=kappa, stall=stall, sig0=sig0, sig_min=sig_min, mu=mu, mu_min=mu_min, qf=qf0,
           boosts=max_boosts, proj_acc=proj_acc, budget=budget, stop_tol=stop_tol, post_ok=post_ok, readout=project_lqr, fid=fid, fid_on=fid_on, mistrust=mistrust, tau=tau, eta=eta,
           dwell=dwell, post_it=post_it, async_=async_, proj_true=proj_true, gn_after=gn_after, widen=widen,
           restart_exh=restart_exh)
a, b = (int(v) for v in rng_.split(':'))
CPU = jax.devices('cpu')[0]; GPU = jax.devices()[0]
toC = lambda a_: jax.device_put(a_, CPU); toG = lambda a_: jax.device_put(a_, GPU)
lms = None
for seed in range(a, b):
  task = make_task(name, seed)
  if lms is None:
    PH0 = dict(smoothing=sig0, iters=100, hess=[1, 0, 0], mu_init=mu, mu_min=mu_min)
    lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[PH0], max_iter=budget + 5, **LMS_KW)
    trans = lms.transcription
    nu = task.nu; N = task.horizon; ncf = trans.nw - nu
    truem = IppasLiftedMultipleShooting(task)
    HS = HomotopyIpPas(lms.solver)
    qidx = list(task.quaternion_w_idxs)
    def _law_roll(x0, us, eps):
      def step(x, u):
        cf = -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)
        return trans.dynamics(x, jp.concatenate([u, cf])), (x, cf)
      xN, (X, cfs) = jax.lax.scan(step, x0, us)
      return jp.concatenate([X, xN[None]]), cfs
    _sc = lambda Q, g, x: jp.where(jp.all(jp.isfinite(x)), util.state_cost(Q, g, x, qidx), jp.inf)
    law_forces = jax.jit(jax.vmap(lambda x, u, eps: -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps), in_axes=(0, 0, None)))
    @jax.jit
    def true_states(x0, us):
      return _troll(x0, us, jp.asarray(0.0))[0]
    @jax.jit
    def retract(Q, g, x0, us, eps):
      X, cfs = _law_roll(x0, us, eps)
      ok = jp.all(jp.isfinite(X))
      X = jp.where(ok, X, jp.tile(x0, (N + 1, 1)))
      return X, jp.concatenate([us, jp.where(ok, cfs, 0.0)], 1), jp.where(ok, _sc(Q, g, X[-1]), jp.inf)
    truem.rollout(task.x_0, np.zeros((N, nu)), 0.0)
    _troll = truem._rollout
    @jax.jit
    def true_eval(Q, g, x0, us):
      X, _ = _troll(x0, us, jp.asarray(0.0))
      return _sc(Q, g, X[-1])
    if project_lqr == 'lqr':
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
      def lqr_readout(xs_, us_, eps_):
        """Applied controls of a TVLQR-tracked true-law rollout of the plan (an exact open-loop trajectory)."""
        A_, B_ = (np.asarray(a_) for a_ in jac_fn(toC(jp.asarray(xs_[:-1])), toC(jp.asarray(us_)), toC(jp.asarray(eps_))))
        n_ = xs_.shape[1]; nq_ = task.model.nq
        Qd = np.diag(np.r_[np.ones(nq_), 0.1 * np.ones(n_ - nq_)]); Rr = 1e-2 * np.eye(nu)
        P = 10 * Qd; K_ = np.zeros((len(us_), nu, n_))
        for kk in range(len(us_) - 1, -1, -1):
          Sm = Rr + B_[kk].T @ P @ B_[kk]
          K_[kk] = -np.linalg.solve(Sm, B_[kk].T @ P @ A_[kk])
          P = Qd + A_[kk].T @ P @ (A_[kk] + B_[kk] @ K_[kk]); P = 0.5 * (P + P.T)
        return closed_loop(toC(jp.asarray(xs_)), toC(jp.asarray(us_)), toC(jp.asarray(K_)))[1]
    plan_goal = jax.jit(lambda Q, g, X: _sc(Q, g, X[-1]))
    @jax.jit
    def diag(S):
      c = S.lin.c
      return jp.stack([S.cur.mu, _linf(c.ch), S.mode.astype(jp.float64)])
  else:
    lms.update(task); truem.update(task)
  Qm = jp.asarray(getattr(task, 'metric_Q', task.Q)); g0 = jp.asarray(task.x_goal); x0 = jp.asarray(task.x_0)
  QmC, g0C, x0C = toC(Qm), toC(g0), toC(x0)
  base = float(trans.contact_smoothing)
  T = dict(solve=0.0, true=0.0, retr=0.0, lqr=0.0)
  def tg(us):
    t0 = time.perf_counter(); r = float(true_eval(QmC, g0C, x0C, toC(us))); T['true'] += time.perf_counter() - t0
    return r
  p_base = trans.params
  def make_prm(sig, boosts):
    trans.params = dataclasses.replace(p_base, Qf=p_base.Qf * qf0 * 10.0 ** boosts) if (qf0 != 1.0 or boosts) else p_base
    hs = [0, 0, 0] if (gn_after and (sig < sig0 * 0.999 or boosts > 0)) else [1, 0, 0]
    prm = lms._params(dict(smoothing=sig, iters=100, hess=hs, mu_init=mu_s, mu_min=mumin_s))
    trans.params = p_base
    prm['hom'] = jp.asarray([sig, 1.0, 0.0, sig, base])
    return prm
  def proj_point(us, sig):
    if proj_true:
      Xt = true_states(x0C, toC(us))
      if bool(jp.all(jp.isfinite(Xt))):
        Xt = toG(Xt); ug = toG(us)
        return Xt, jp.concatenate([ug, law_forces(Xt[:-1], ug, jp.asarray(base * sig))], 1), None
    return sim(us, sig)
  def sim(us, sig):
    t0 = time.perf_counter()
    X, W, js = retract(QmC, g0C, x0C, toC(us), toC(jp.asarray(base * sig)))
    js = float(js); T['retr'] += time.perf_counter() - t0
    return toG(X), toG(W), js
  tic = time.perf_counter()
  mu_s, mumin_s = mu, mu_min; it_off = 0; n_restart = 0
  sig = sig0; boosts = 0; prm = make_prm(sig, boosts)
  u_inc = jp.zeros((N, nu)); r_inc = tg(u_inc); its_ok = None; t_ok = None; n_ok = 0
  Xs, Ws, _ = sim(u_inc, sig)
  if init_plan:
    zp = np.load(init_plan)
    Xs = toG(jp.asarray(zp['xs'])); Ws = toG(jp.concatenate([jp.asarray(zp['us']), jp.asarray(zp['cs'])], 1))
    ri = tg(jp.asarray(zp['us']))
    if ri < r_inc:
      r_inc, u_inc = ri, jp.asarray(zp['us'])
  t0 = time.perf_counter(); S = HS.start(prm, Xs, Ws, m, max_iter=budget); T['solve'] += time.perf_counter() - t0
  last_acc = 0; events = []; trace = []; reason = 'budget'; j = 1
  r0 = r_inc; P_rec = None; R_rec = None; last_change = 0
  while True:
    t0 = time.perf_counter(); it = it_off + int(S.it); T['solve'] += time.perf_counter() - t0
    paused_now = HS.paused(S)
    S_next = None
    if async_ and paused_now and it < budget:
      S_next = HS.resume(prm, S, it - it_off + m)     # dispatched now: the GPU runs the next chunk during the CPU read-out
    W = S.cur.w[:, :nu]
    r = tg(W)
    if project_lqr == 'lqr':
      t0 = time.perf_counter()
      Ul = lqr_readout(np.asarray(S.cur.x), np.asarray(W), base * sig)
      T['lqr'] += time.perf_counter() - t0
      rl = tg(Ul)
      if rl < r:
        r, W = rl, Ul
    d = np.asarray(diag(S)) if not async_ else np.array([np.nan, np.nan, 0.0])
    trace.append((it, sig, boosts, round(r, 5), round(r_inc, 5), float(d[1]), int(d[2])))
    do_proj = False
    # trust-region ratio test on the read-out stream: the plan set a record but the true law did not follow
    mis = False
    if mistrust:
      p = float(plan_goal(Qm, g0, S.cur.x))
      if P_rec is None:
        P_rec, R_rec = p, r
      else:
        if P_rec - p > tau * P_rec and r_inc < r0 and (R_rec - r) < eta * (P_rec - p) and it - last_change >= dwell:
          mis = True
        P_rec, R_rec = min(P_rec, p), min(R_rec, r)
    acc_now = r < r_inc
    if r < r_inc:
      u_inc, r_inc, last_acc = W, r, it
      if r_inc < 0.01:
        n_ok += 1
        if its_ok is None:
          its_ok = it; t_ok = time.perf_counter() - tic
      do_proj = bool(proj_acc)
      # fidelity: sharpen while the surrogate is inaccurate at the incumbent
      while fid_on == 'accept' and sig > sig_min * 1.0001:
        _, _, js = sim(u_inc, sig)
        # smoothing error only: the same planning law at the finest smoothing (fid=smooth), or the true law (fid=true)
        jref = sim(u_inc, sig_min)[2] if fid == 'smooth' else r_inc
        if abs(js - jref) <= kappa * r_inc:
          break
        sig = max(sig_min, sig * 0.1); prm = make_prm(sig, boosts); do_proj = True
        events.append(('sharpen', it, sig, round(js, 5), round(r_inc, 5)))
    fresh = False
    if mis or (not acc_now and it - last_acc >= stall):
      why = 'mistrust' if mis else 'stall'
      inacc = False
      undisc = widen and r_inc > (1.0 - 0.25) * r0     # contact not yet made: more attraction, not sharpening
      if undisc and (mu_s < 0.1 * 0.999 or sig < 10.0 * 0.999):
        if mu_s < 0.1 * 0.999:
          mu_s = min(0.1, mu_s * 10); mumin_s = max(mumin_s, mu_s); events.append((why + '-widen-mu', it, mu_s))
        else:
          sig = min(10.0, sig * 10); events.append((why + '-widen-sig', it, sig))
        prm = make_prm(sig, boosts); do_proj = True; last_acc = it; last_change = it; P_rec = None
        why = None
      if fid_on == 'stall' and sig > sig_min * 1.0001:
        js = sim(u_inc, sig)[2]; jref = sim(u_inc, sig_min)[2] if fid == 'smooth' else r_inc
        inacc = abs(js - jref) > kappa * r_inc
      if why is None:
        pass
      elif sig > sig_min * 1.0001 and (fid_on == 'accept' or inacc or boosts >= max_boosts):
        sig = max(sig_min, sig * 0.1); events.append((why + '-sharpen', it, sig))
      elif boosts < max_boosts:
        boosts += 1; events.append((why + '-boost', it, boosts))
      elif n_restart < restart_exh and it < budget - 2 * m:
        n_restart += 1; fresh = True; events.append((why + '-restart', it))   # fresh IP from the incumbent
      else:
        reason = 'exhausted'; break
      if why is not None:
        prm = make_prm(sig, boosts); do_proj = True; last_acc = it; last_change = it; P_rec = None
    if r_inc <= stop_tol:
      reason = 'done'; break
    if post_ok and n_ok >= post_ok:
      reason = 'post-ok'; break
    if post_it and its_ok is not None and it - its_ok >= post_it:
      reason = 'post-it'; break
    if it >= budget or not paused_now:
      reason = 'budget' if it >= budget else 'solver:' + ippas.STATUS_NAMES.get(int(S.status), str(int(S.status)))
      break
    j += 1
    if S_next is not None:
      S = S_next                              # model changes act on the advanced state (one chunk later)
      if do_proj:
        Xs, Ws, _ = proj_point(u_inc, sig)
        S = HS.project(prm, S, Xs, Ws)
    else:
      if fresh:
        Xs, Ws, _ = proj_point(u_inc, sig); it_off = it
        t0 = time.perf_counter(); S = HS.start(prm, Xs, Ws, m, max_iter=budget - it); T['solve'] += time.perf_counter() - t0
        continue
      if do_proj:
        Xs, Ws, _ = proj_point(u_inc, sig)
        S = HS.project(prm, S, Xs, Ws)
        S = S._replace(cur=S.cur._replace(mu=jp.maximum(S.cur.mu, jp.asarray(mu_s))))
      t0 = time.perf_counter(); S = HS.resume(prm, S, it - it_off + m); T['solve'] += time.perf_counter() - t0
  t = time.perf_counter() - tic
  row = dict(task=name, label=label, seed=seed, true_goal=r_inc, true_ok=bool(r_inc < 0.01), it=int(trace[-1][0]),
             its_ok=its_ok, t_ok=t_ok, reason=reason, time=t, timing={k_: round(v, 3) for k_, v in T.items()},
             events=events, trace=trace, cfg=cfg, max_smoothing=sig0)
  print(json.dumps({k_: v for k_, v in row.items() if k_ not in ('trace', 'cfg')}), flush=True)
  with open(out, 'a') as fo:
    fo.write(json.dumps(row) + '\n')
  if os.environ.get('SAVE_DIR'):
    os.makedirs(os.environ['SAVE_DIR'], exist_ok=True)
    np.savez(f"{os.environ['SAVE_DIR']}/{label}_{name}_{seed}.npz", us=np.asarray(u_inc))
