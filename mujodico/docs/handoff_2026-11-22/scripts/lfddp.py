"""LFDDP: feasibility-driven DDP on the lifted LMS variables (x, u, cf), with model management.

Problem (the same NLP IP-PAS solves; LMS transcription of the wrapper):
    min  sum_k l(x_k, u_k) + l_N(x_N)
    s.t. x_{k+1} = f(x_k, u_k, cf_k)                    (dynamics given the contact forces)
         h(x_k, u_k, cf_k) = cf_k - Phi_s(x_k, u_k) = 0  (lifted contact consistency, smoothing s)
         u in [u_lb, u_ub];  |qvel| <= v_max (exterior quadratic penalty, as the IP's state bound)

Iterate: (X, U, CF) with gaps  fbar_{k+1} = f(x_k, u_k, cf_k) - x_{k+1},  hbar_k = h(x_k, u_k, cf_k).

Backward pass (Riccati / DDP, Gauss-Newton or with lagged dynamics curvature): since dh/dcf = I the
contact-force step is eliminated exactly, dcf = Phi_x dx + Phi_u du - hbar, leaving
    dx' = A dx + B du + a,   A = f_x + f_cf Phi_x,  B = f_u + f_cf Phi_u,  a = fbar - f_cf hbar
and a box-constrained QP per stage for du (projected Newton on the free set), Levenberg-Marquardt
regularization on Quu.

Forward pass (FDDP nonlinear rollout with gap contraction):
    u^ = clip(u + alpha k + K (x^ - x)),  cf^ = Phi_s(x^, u^) + (1-alpha) hbar,
    x^' = f(x^, u^, cf^) - (1-alpha) fbar
From a consistent start every iterate is an exact trajectory of the smoothed law.

Model management (as PIP): every iteration the new controls are read out under the TRUE law (CPU), open loop
and with the DDP feedback gains; the best is the incumbent.  When the smoothing level is solved (expected
decrease below tol) or progress stalls, change the model: sharpen s by 10 if the smoothing error at the
incumbent |J_s(u*) - J_smin(u*)| > kappa r*, else terminal weight x10 (<= --boosts), then continue from the
incumbent's controls re-simulated at the new level.

usage: lfddp.py <Task> <a:b> <label> <out.jsonl> [--sig0 1] [--sig-min 1e-3] [--kappa 0.25] [--stall 20]
       [--budget 250] [--stop-tol 3e-3] [--boosts 2] [--vel-w 1e3] [--curv 0|1] [--readout open|fb]
       [--lin-dev gpu|cpu] [--bf-dev cpu|gpu] [--tol-d 1e-4]"""
import os, sys, json, time, dataclasses
if '--par-ls' in sys.argv and sys.argv[sys.argv.index('--par-ls') + 1] != '0':
  # parallel line search: several CPU "devices" (one per step size), set before jax is imported
  os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_force_host_platform_device_count=8').strip()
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
import hard_tasks  # noqa
import extra_tasks  # noqa
from reloc_lms import LMS_KW


def _vjf(fun, argnums):
  """value and forward-mode Jacobian(s)."""
  def g(*a):
    J, y = jax.jacfwd(lambda *b: (fun(*b), fun(*b)), argnums=argnums, has_aux=True)(*a)
    return y, J
  return g


def _boxqp(H, g, Hx, lo, hi, iters=4):
  """min 1/2 k'Hk + g'k s.t. lo <= k <= hi (projected Newton); gains of the free set."""
  n = g.shape[0]
  I = jp.eye(n)
  k = jp.clip(-jp.linalg.solve(H, g), lo, hi)
  free = jp.ones(n, bool)
  for _ in range(iters):
    gr = g + H @ k
    clamped = ((k <= lo + 1e-12) & (gr > 0)) | ((k >= hi - 1e-12) & (gr < 0))
    free = ~clamped
    FF = free[:, None] & free[None, :]
    Hf = jp.where(FF, H, I)
    kc = jp.where(clamped, k, 0.0)
    rhs = jp.where(free, -(g + H @ kc), 0.0)
    k = jp.clip(jp.where(free, jp.linalg.solve(Hf, rhs), k), lo, hi)
  FF = free[:, None] & free[None, :]
  Hf = jp.where(FF, H, I)
  K = jp.where(free[:, None], -jp.linalg.solve(Hf, jp.where(free[:, None], Hx, 0.0)), 0.0)
  return k, K


class LFDDP:

  def __init__(self, task, lms, vel_bound=5.0, vel_w=1e3, curv=False, clear_w=None, clear_margin=0.0):
    trans = lms.transcription
    self.trans = trans
    m = task.model
    self.nq, self.nv, self.nu, self.N, self.nx = m.nq, m.nv, task.nu, task.horizon, task.nx
    nu = self.nu; nq, nv = self.nq, self.nv
    self.ncf = ncf = trans.nw - nu
    self.base = float(trans.contact_smoothing)
    lb, ub = (np.asarray(b_, float) for b_ in task.u_bounds) if task.u_bounds is not None else (np.full(nu, -np.inf), np.full(nu, np.inf))
    self.lb, self.ub = jp.asarray(lb), jp.asarray(ub)
    cf_lb = np.asarray(trans.w_bounds[0], float)[nu:]
    self.bmask = jp.asarray(np.isfinite(cf_lb))
    # normal force of each contact as a linear map of the lifted forces: pyramidal = sum of its edge forces,
    # elliptic = the normal component, frictionless = the single component
    from mujodico.trajopt._src import transcriptions as trx
    mm = trx.mjx.put_model(m, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=task.contact_smoothing)
    _, contacts = trx._extract_contact_indices(mm)
    G = np.zeros((len(contacts), ncf))
    for i, ct in enumerate(contacts):
      if ct.type == trx._Contact.Type.PYRAMIDAL:
        G[i, ct.cf_index:ct.cf_index + 2 * (ct.dim - 1)] = 1.0
      else:
        G[i, ct.cf_index] = 1.0
    self.G = G = jp.asarray(G)
    self.ncontact = G.shape[0]
    NFLOOR = 1e-30
    f = trans.dynamics
    law = lambda x, u, eps: -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)
    self.law = law

    clear = getattr(lms, '_clear_x0', None)     # link-object clearance g(q) >= 0 of the task (None if absent)
    cspec = getattr(lms._build_task, 'clearance_spec', None) or {}
    cw = float(clear_w if clear_w is not None else cspec.get('terminal_weight', 1e5))
    self.has_clear = clear is not None

    def vpen(x):
      v = x[nq:nq + nv]
      pen = vel_w * jp.sum(jp.maximum(jp.abs(v) - vel_bound, 0.0) ** 2)
      if clear is not None:
        pen = pen + cw * jp.sum(jp.minimum(clear(x) - clear_margin, 0.0) ** 2)
      return pen

    def lst(x, u, P):
      return trans.stage_cost(x, jp.concatenate([u, jp.zeros(ncf)]), P) + vpen(x)

    def lterm(x, P):
      return trans.terminal_cost(x, P) + vpen(x)
    self.lst, self.lterm = lst, lterm

    def bar(c, mu):   # log barrier on each contact's normal force (contact attraction on the far-field tail)
      n = G @ c
      return -mu * jp.sum(jp.log(jp.maximum(n, NFLOOR)))
    self.bar = bar

    def lin(X, U, C, eps, P, lam, mu):
      def stage(x, u, c, xn, lm):
        w = jp.concatenate([u, c])
        fv, (fx, fw) = _vjf(f, (0, 1))(x, w)
        lv, (Lx, Lu) = _vjf(law, (0, 1))(x, u, eps)
        fu, fc = fw[:, :nu], fw[:, nu:]
        A = fx + fc @ Lx; B = fu + fc @ Lu
        fbar = fv - xn; hbar = c - lv
        a = fbar - fc @ hbar
        lx, lu = jax.grad(lst, (0, 1))(x, u, P)
        (lxx, lxu), (lux, luu) = jax.hessian(lst, (0, 1))(x, u, P)
        # barrier in the lifted variable, mapped through the linearized consistency dcf = Lx dx + Lu du - hbar
        n = G @ c; live = n > NFLOOR; nb = jp.where(live, n, 1.0)
        gn = jp.where(live, -mu / nb, 0.0); Hn = jp.where(live, mu / nb ** 2, 0.0)
        gne = gn - Hn * (G @ hbar)
        Nx, Nu = G @ Lx, G @ Lu
        lx = lx + Nx.T @ gne; lu = lu + Nu.T @ gne
        lxx = lxx + Nx.T @ (Hn[:, None] * Nx); lux = lux + Nu.T @ (Hn[:, None] * Nx); luu = luu + Nu.T @ (Hn[:, None] * Nu)
        if curv:   # lagged dynamics curvature: Hessian of lam' F(x, u) with F the composite smoothed step
          Fc = lambda x_, u_: lm @ f(x_, jp.concatenate([u_, law(x_, u_, eps)]))
          (cxx, cxu), (cux, cuu) = jax.hessian(Fc, (0, 1))(x, u)
          lxx = lxx + cxx; lux = lux + cux; luu = luu + cuu
        return A, B, a, lx, lu, lxx, lux, luu, fbar, hbar
      out = jax.vmap(stage)(X[:-1], U, C, X[1:], lam)
      return out + (jax.grad(lterm)(X[-1], P), jax.hessian(lterm)(X[-1], P))
    self._lin = jax.jit(lin)

    def backward(L, U, reg):
      A, B, a, lx, lu, lxx, lux, luu, fbar, hbar, VxN, VxxN = L
      I = jp.eye(nu)
      def step(carry, inp):
        Vx, Vxx = carry
        A_, B_, a_, lx_, lu_, lxx_, lux_, luu_, u_ = inp
        Vx_ = Vx + Vxx @ a_
        Qx = lx_ + A_.T @ Vx_; Qu = lu_ + B_.T @ Vx_
        Qxx = lxx_ + A_.T @ Vxx @ A_; Quu = luu_ + B_.T @ Vxx @ B_; Qux = lux_ + B_.T @ Vxx @ A_
        Qr = 0.5 * (Quu + Quu.T) + reg * I
        ok = jp.all(jp.isfinite(jp.linalg.cholesky(Qr)))
        k, K = _boxqp(Qr, Qu, Qux, self.lb - u_, self.ub - u_)
        Vx_n = Qx + K.T @ Quu @ k + K.T @ Qu + Qux.T @ k
        Vxx_n = Qxx + K.T @ Quu @ K + K.T @ Qux + Qux.T @ K
        Vxx_n = 0.5 * (Vxx_n + Vxx_n.T)
        return (Vx_n, Vxx_n), (k, K, k @ Qu, k @ Quu @ k, ok, Vx_)
      (Vx0, _), (k, K, d1, d2, ok, lam) = jax.lax.scan(step, (VxN, VxxN), (A, B, a, lx, lu, lxx, lux, luu, U), reverse=True)
      return k, K, jp.sum(d1), jp.sum(d2), jp.all(ok), lam
    self._bwd = jax.jit(backward)

    def forward(X, U, C, k, K, fbar, hbar, alpha, eps, x0, P, mu, kscale=0.0):
      fb_next = fbar            # fbar[k] is the gap at x_{k+1}
      def step(xh, inp):
        x, u, kk, KK, fb, hb = inp
        uh = jp.clip(u + alpha * kk + jp.where(kscale > 0, alpha, 1.0) * (KK @ (xh - x)), self.lb, self.ub)
        ch = law(xh, uh, eps) + (1.0 - alpha) * hb
        xn = f(xh, jp.concatenate([uh, ch])) - (1.0 - alpha) * fb
        return xn, (xh, uh, ch)
      xN, (Xh, Uh, Ch) = jax.lax.scan(step, x0, (X[:-1], U, k, K, fb_next, hbar))
      Xh = jp.concatenate([Xh, xN[None]])
      J = jnp_cost(Xh, Uh, Ch, P, mu)
      ok = jp.all(jp.isfinite(Xh))
      return Xh, Uh, Ch, jp.where(ok, J, jp.inf)

    def jnp_cost(X, U, C, P, mu):
      return (jp.sum(jax.vmap(lst, (0, 0, None))(X[:-1], U, P)) + lterm(X[-1], P) +
              jp.sum(jax.vmap(bar, (0, None))(C, mu)))
    self._fwd = jax.jit(forward)
    # all line-search step sizes in one call (one batched rollout instead of up to five sequential ones)
    self._fwd_b = jax.jit(jax.vmap(forward, in_axes=(None,) * 7 + (0,) + (None,) * 5))
    cpus = jax.devices('cpu')
    self.ncpu = len(cpus)
    # (pmap over CPU devices segfaults in XLA's compiler for the SAP while-loops; the driver dispatches
    #  single-device calls on separate CPU devices concurrently instead)
    self._cost = jax.jit(jnp_cost)

    def rollout(x0, U, eps):
      def step(x, u):
        c = law(x, u, eps)
        return f(x, jp.concatenate([u, c])), (x, c)
      xN, (X, C) = jax.lax.scan(step, x0, U)
      return jp.concatenate([X, xN[None]]), C
    self._roll = jax.jit(rollout)
    self._forces = jax.jit(jax.vmap(law, in_axes=(0, 0, None)))


if __name__ == '__main__':
  name, rng_, label, out = sys.argv[1:5]
  args = sys.argv[5:]
  opt = lambda k, d, f=float: f(args[args.index(k) + 1]) if k in args else d
  sig0 = opt('--sig0', 1.0); sig_min = opt('--sig-min', 1e-3); kappa = opt('--kappa', 0.25)
  stall = opt('--stall', 20, int); budget = opt('--budget', 250, int); stop_tol = opt('--stop-tol', 3e-3)
  max_boosts = opt('--boosts', 2, int); vel_w = opt('--vel-w', 1e3); curv = bool(opt('--curv', 0, int))
  readout = opt('--readout', 'fb', str); tol_d = opt('--tol-d', 1e-4)
  lin_dev = opt('--lin-dev', 'gpu', str); bf_dev = opt('--bf-dev', 'cpu', str)
  reg0 = opt('--reg0', 1e-6); verbose = opt('--verbose', 0, int)
  mu0 = opt('--mu0', 1e-2); mu_fac = opt('--mu-fac', 0.1)
  # (1) step control
  lm = opt('--lm', 0, int)            # regularization follows the accepted step size (Levenberg-Marquardt)
  kscale = opt('--kscale', 0.0)       # 1: scale the feedback term by alpha too (diagnostic)
  # (2) smoothing of the FDDP phase, ratio test
  sig_ddp = opt('--sig-ddp', 0.0)     # >0: smoothing of the FDDP phase after a warm start (fixed warm start)
  mistrust = opt('--mistrust', 0, int); tau = opt('--tau', 0.05); eta = opt('--eta', 0.25)
  dwell = opt('--dwell', 0, int)              # FDDP phase: iterations at a model level before the ratio test may fire
  handoff_mucut = opt('--handoff-mucut', 0, int)   # 1: also cut the barrier when the hand-off sharpens
  # (3) warm start
  init_plan = opt('--init-plan', None, str)   # npz with xs, us, cs: start LFDDP from this (lifted, possibly gapped) plan
  warm = 'init' if init_plan else opt('--warm', 'fixed' if '--warm-ip' in args else 'none', str)   # none | fixed | pip | init
  warm_ip = opt('--warm-ip', 20, int)  # fixed: IP iterations; pip: cap on IP iterations before a forced hand-off
  ip_mu = opt('--ip-mu', 1e-3); ip_mumin = opt('--ip-mumin', 1e-2); ip_stall = opt('--ip-stall', 20, int)
  handoff_from = opt('--handoff-from', 'iterate', str)   # iterate (gapped IP iterate) | incumbent | true
  restart = opt('--restart', 'sim', str)   # model-change restarts: sim (smoothed simulation of the incumbent's
                                           # controls) | true (incumbent's TRUE states, smoothed-law forces; gaps)
  cycle = opt('--cycle', 0, int)           # >0: when LFDDP exhausts its model changes short of the goal, re-explore
                                           # with the lifted IP from the incumbent (at most this many times)
  ip_cycle = opt('--ip-cycle', 40, int); total_budget = opt('--total-budget', 400, int)
  nu_merit = opt('--nu-merit', 1e3)
  # (4) read-outs, (5) line search
  ro_every = opt('--ro-every', 1, int)
  par_ls = opt('--par-ls', 0, int)
  ls_mode = 'par' if par_ls else opt('--ls', 'batch', str)   # seq | batch | par
  cfg = {k_: v_ for k_, v_ in dict(locals()).items() if k_ in (
      'sig0', 'sig_min', 'kappa', 'stall', 'budget', 'stop_tol', 'max_boosts', 'vel_w', 'curv', 'readout', 'tol_d',
      'lin_dev', 'bf_dev', 'reg0', 'mu0', 'mu_fac', 'lm', 'kscale', 'sig_ddp', 'mistrust', 'tau', 'eta', 'warm',
      'warm_ip', 'ip_mu', 'ip_mumin', 'ip_stall', 'handoff_from', 'nu_merit', 'ro_every', 'ls_mode', 'dwell',
      'handoff_mucut', 'restart', 'cycle', 'ip_cycle', 'total_budget')}
  a, b = (int(v) for v in rng_.split(':'))
  CPUS = jax.devices('cpu'); CPU = CPUS[0]; GPU = jax.devices()[0]
  DL = GPU if lin_dev == 'gpu' else CPU; DB = GPU if bf_dev == 'gpu' else CPU
  toL = lambda t: jax.device_put(t, DL); toB = lambda t: jax.device_put(t, DB); toC = lambda t: jax.device_put(t, CPU)
  toG = lambda t: jax.device_put(t, GPU)
  ALPHAS = tuple(float(v) for v in opt('--alphas', '1,0.5,0.25,0.1,0.03', str).split(','))
  _LMF = {1.0: 0.25, 0.5: 1.0, 0.25: 3.0, 0.1: 10.0, 0.03: 30.0}
  LMF = {a_: _LMF.get(a_, 0.25 if a_ >= 1.0 else min(30.0, 0.75 / a_)) for a_ in ALPHAS}
  S = None
  for seed in range(a, b):
    task = make_task(name, seed)
    if S is None:
      PHip = dict(smoothing=sig0, iters=10, hess=[1, 0, 0], mu_init=ip_mu, mu_min=ip_mumin)
      lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[PHip], max_iter=max(10, warm_ip + 10), **LMS_KW)
      truem = IppasLiftedMultipleShooting(task)
      S = LFDDP(task, lms, vel_w=vel_w, curv=curv, clear_w=opt('--clear-w', None, float),
                clear_margin=opt('--clear-margin', 0.0))
      trans = lms.transcription
      qidx = list(task.quaternion_w_idxs)
      if warm == 'pip':
        from homotopy import HomotopyIpPas
        HS = HomotopyIpPas(lms.solver)
      truem.rollout(task.x_0, np.zeros((task.horizon, task.nu)), 0.0)
      _troll = truem._rollout
      _true_step = truem.transcription.true_step
      _sc = lambda Q, g, x: jp.where(jp.all(jp.isfinite(x)), util.state_cost(Q, g, x, qidx), jp.inf)
      @jax.jit
      def true_eval(Q, g, x0, us):
        X, _ = _troll(x0, us, jp.asarray(0.0))
        return _sc(Q, g, X[-1])
      def _true_one(s, Q, g, Xp, Up, K):
        """true-law rollout with gains s*K about the plan (s = 0: open loop)"""
        def body(x, k):
          u = jp.clip(Up[k] + s * (K[k] @ (x - Xp[k])), S.lb, S.ub)
          xn, _ = _true_step(x, u, jp.asarray(0.0))
          return xn, u
        xN, Ua = jax.lax.scan(body, Xp[0], jp.arange(Up.shape[0]))
        return _sc(Q, g, xN), Ua
      true_both = jax.jit(jax.vmap(_true_one, in_axes=(0, None, None, None, None, None)))   # fused: open + feedback
      true_one = jax.jit(_true_one)
      par_ro = ls_mode == 'par' and len(CPUS) >= 7
      plan_goal = jax.jit(lambda Q, g, X: _sc(Q, g, X[-1]))
    else:
      lms.update(task); truem.update(task)
    Qm = jp.asarray(getattr(task, 'metric_Q', task.Q)); g0 = jp.asarray(task.x_goal); x0 = jp.asarray(task.x_0)
    QmC, g0C, x0C = toC(Qm), toC(g0), toC(x0); x0B = toB(x0); QmB, g0B = toB(Qm), toB(g0)
    N, nu, nx = S.N, S.nu, S.nx
    p_base = trans.params
    Pof = lambda boosts: dataclasses.replace(p_base, Qf=p_base.Qf * 10.0 ** boosts) if boosts else p_base
    T = dict(ip=0.0, lin=0.0, bwd=0.0, fwd=0.0, true=0.0, xfer=0.0)
    def tg(us):
      t0 = time.perf_counter(); r = float(true_eval(QmC, g0C, x0C, toC(us))); T['true'] += time.perf_counter() - t0
      return r
    def sim(us, sig):
      return S._roll(x0B, toB(us), toB(jp.asarray(S.base * sig)))
    def sgoal(us, sig):
      return float(plan_goal(QmB, g0B, sim(us, sig)[0]))
    tic = time.perf_counter()
    sig = sig0; boosts = 0; mu = mu0
    U = toB(jp.zeros((N, nu))); X, C = sim(U, sig)
    u_inc = U; r_inc = tg(U); r0 = r_inc; its_ok = None; t_ok = None
    ip_its = 0; handoff = None; events = []
    def restart_point(us, sig_, mode):
      """sim: smoothed-law simulation of us; true: the TRUE-law states of us with smoothed-law forces (consistent
      per stage; dynamics gaps where the smoothed and true laws differ, which FDDP / the IP close)."""
      if mode == 'auto':   # true states only if the smoothed simulation does not reproduce the incumbent's outcome
        Xs_, Cs_ = sim(us, sig_)
        js_ = float(plan_goal(QmB, g0B, Xs_))
        if abs(js_ - r_inc) <= kappa * max(r_inc, 1e-3):
          return Xs_, Cs_
        mode = 'true'
      if mode == 'true':
        Xt = toB(truem._rollout(x0C, toC(us), jp.asarray(0.0))[0])
        if bool(jp.all(jp.isfinite(Xt))):
          return Xt, S._forces(Xt[:-1], toB(us), toB(jp.asarray(S.base * sig_)))
      return sim(us, sig_)

    def start_point(Sip, sig_, mode):
      if mode == 'iterate' and Sip is not None:
        Wi = np.asarray(Sip.cur.w)
        return toB(jp.asarray(np.asarray(Sip.cur.x))), toB(jp.asarray(Wi[:, :nu])), toB(jp.asarray(Wi[:, nu:]))
      Xr, Cr = restart_point(u_inc, sig_, mode if mode in ('true', 'auto') else 'sim')
      return Xr, u_inc, Cr

    def explore(Us, Xs, Cs, sig_, boosts_, cap):
      """Lifted IP exploration (PIP loop: IP chunks of 5, true-law read-outs, ratio test, stall) from (Xs, Us, Cs)
      at smoothing sig_ until its first model-change event.  Updates the incumbent."""
      global r_inc, u_inc, its_ok, t_ok
      t0 = time.perf_counter()
      trans.params = Pof(boosts_); prm = lms._params(dict(PHip, smoothing=sig_)); trans.params = p_base
      prm['hom'] = jp.asarray([sig_, 1.0, 0.0, sig_, S.base])
      Sip = HS.start(prm, toG(Xs), toG(jp.concatenate([toB(Us), toB(Cs)], 1)), 5, max_iter=cap)
      P_rec = None; R_rec = None; last_acc = 0; r_ref = r_inc
      while True:
        it_ip = int(Sip.it)
        Wg = Sip.cur.w[:, :nu]; r = tg(Wg)
        p = float(plan_goal(toG(Qm), toG(g0), Sip.cur.x))
        mis = False
        if P_rec is None:
          P_rec, R_rec = p, r
        else:
          if P_rec - p > tau * P_rec and r_inc < r0 and (R_rec - r) < eta * (P_rec - p):
            mis = True
          P_rec, R_rec = min(P_rec, p), min(R_rec, r)
        if r < r_inc:
          r_inc, u_inc, last_acc = r, toB(Wg), it_ip
          if its_ok is None and r_inc < 0.01:
            its_ok = it_ip; t_ok = time.perf_counter() - tic
        if r_inc <= stop_tol:
          hand = 'done'; break
        if mis or it_ip - last_acc >= ip_stall or it_ip >= cap or not HS.paused(Sip):
          hand = 'mistrust' if mis else ('stall' if it_ip - last_acc >= ip_stall else 'cap'); break
        Sip = HS.resume(prm, Sip, it_ip + 5)
      T['ip'] += time.perf_counter() - t0
      return Sip, hand, it_ip

    # ---------------- phase A: lifted IP exploration ----------------
    if warm == 'init':
      zp = np.load(init_plan)
      X, U, C = toB(jp.asarray(zp['xs'])), toB(jp.asarray(zp['us'])), toB(jp.asarray(zp['cs']))
      r = tg(U)
      if r < r_inc:
        r_inc, u_inc = r, U
      handoff = 'init'
    elif warm == 'fixed':
      t0 = time.perf_counter()
      prm = lms._params(PHip)
      Sip = lms.solver.solve(prm, toG(X), toG(jp.concatenate([jp.zeros((N, nu)), C], 1)), max_iter=warm_ip)
      Xi, Wi = np.asarray(Sip.cur.x), np.asarray(Sip.cur.w)
      ip_its = int(Sip.it); T['ip'] += time.perf_counter() - t0
      Ui = toB(jp.asarray(Wi[:, :nu])); r = tg(Ui)
      if r < r_inc:
        r_inc, u_inc = r, Ui
      X, U, C = toB(jp.asarray(Xi)), Ui, toB(jp.asarray(Wi[:, nu:]))
      handoff = 'fixed'
      if sig_ddp > 0:
        sig = sig_ddp
    elif warm == 'pip':
      Sip, handoff, ip_its = explore(U, X, C, sig0, 0, warm_ip)
      # PIP's model-management decision at the hand-off
      if handoff != 'done':
        if sig_ddp > 0:
          sig = sig_ddp
        elif sig > sig_min * 1.0001 and abs(sgoal(u_inc, sig) - sgoal(u_inc, sig_min)) > kappa * r_inc:
          sig = sig * 0.1; mu = mu * (mu_fac if handoff_mucut else 1.0)
        else:
          boosts = 1
        events.append(('handoff-' + handoff, ip_its, sig, boosts))
      X, U, C = start_point(Sip, sig, handoff_from)
    P = Pof(boosts)
    # ---------------- phase B: LFDDP ----------------
    lam = jp.zeros((N, nx))
    reg = reg0; it = 0; last_acc = 0; trace = []; reason = 'budget'; n_acc = 0
    P_rec = None; R_rec = None; alpha = None; last_change = 0; n_cycle = 0
    J = float(S._cost(X, U, C, toB(P), toB(jp.asarray(mu))))
    while it < budget and handoff != 'done' and r_inc > stop_tol and ip_its + it < total_budget:
      it += 1
      eps = jp.asarray(S.base * sig)
      t0 = time.perf_counter()
      L = S._lin(toL(X), toL(U), toL(C), toL(eps), toL(P), toL(lam), toL(jp.asarray(mu))); L = jax.block_until_ready(L)
      T['lin'] += time.perf_counter() - t0
      t0 = time.perf_counter(); L = toB(L); T['xfer'] += time.perf_counter() - t0
      fbar, hbar = L[8], L[9]
      G0 = float(jp.sum(jp.abs(fbar)) + jp.sum(jp.abs(hbar)))
      Jtask = J - float(jp.sum(jax.vmap(S.bar, (0, None))(C, toB(jp.asarray(mu)))))
      accepted = False; conv = False
      muB, epsB, PB = toB(jp.asarray(mu)), toB(eps), toB(P); ksB = toB(jp.asarray(kscale))
      for _try in range(8):
        t0 = time.perf_counter()
        k, K, d1, d2, ok, lam_n = S._bwd(L, U, toB(jp.asarray(reg)))
        d1, d2, ok = float(d1), float(d2), bool(ok)
        T['bwd'] += time.perf_counter() - t0
        if not ok:
          reg = max(reg * 10, 1e-4); continue
        if verbose:
          print(f'  it {it} try {_try} reg {reg:.1e} d1 {d1:.3e} J {J:.4f} G0 {G0:.2e}', flush=True)
        if G0 <= 1e-9 and abs(d1) < tol_d * max(Jtask, 1e-3):
          conv = True; break
        t0 = time.perf_counter()
        if ls_mode == 'par':   # one step size per CPU device, dispatched concurrently
          outs = []
          for ia, al in enumerate(ALPHAS):
            dv = CPUS[ia]
            outs.append(S._fwd(*[jax.device_put(t_, dv) for t_ in (X, U, C, k, K, fbar, hbar)],
                               jax.device_put(jp.asarray(al), dv), *[jax.device_put(t_, dv) for t_ in (epsB, x0B, PB, muB, ksB)]))
          Xb = [o[0] for o in outs]; Ub = [o[1] for o in outs]; Cb = [o[2] for o in outs]
          Jb = np.array([float(o[3]) for o in outs])
        elif ls_mode == 'batch':
          Xb, Ub, Cb, Jb = S._fwd_b(X, U, C, k, K, fbar, hbar, toB(jp.asarray(ALPHAS)), epsB, x0B, PB, muB, ksB)
          Jb = np.asarray(Jb)
        for ia, al in enumerate(ALPHAS):
          if ls_mode == 'seq':
            Xn, Un, Cn, Jn = S._fwd(X, U, C, k, K, fbar, hbar, toB(jp.asarray(al)), epsB, x0B, PB, muB, ksB)
            Jn = float(Jn)
          else:
            Jn = float(Jb[ia])
          exp = al * d1 + 0.5 * al * al * d2
          if G0 > 1e-9:
            okm = np.isfinite(Jn) and Jn + nu_merit * (1 - al) * G0 < J + nu_merit * G0
          else:
            okm = np.isfinite(Jn) and Jn - J <= 1e-4 * exp and Jn < J
          if okm:
            if ls_mode != 'seq':
              Xn, Un, Cn = toB(Xb[ia]), toB(Ub[ia]), toB(Cb[ia])
            accepted = True; alpha = al; break
        T['fwd'] += time.perf_counter() - t0
        if accepted:
          break
        reg = max(reg * 10, 1e-4)
        if reg > 1e8:
          break
      mis = False
      if accepted:
        X, U, C, J = Xn, Un, Cn, Jn; lam = lam_n
        reg = min(max(reg * LMF[alpha], 1e-9), 1e6) if lm else max(reg / 3.0, 1e-9)
        n_acc += 1
        if n_acc % ro_every == 0:
          t0 = time.perf_counter()
          if readout == 'fb':
            sv = np.array([0.0, 1.0])
            if par_ro:   # open-loop and feedback read-outs on two CPU devices, concurrently
              o2 = [true_one(*[jax.device_put(t_, CPUS[5 + i]) for t_ in (jp.asarray(sv[i]), QmC, g0C, X, U, K)]) for i in range(2)]
              rs = np.array([float(o[0]) for o in o2]); Us = [o[1] for o in o2]
            else:
              rs, Us = true_both(toC(jp.asarray(sv)), QmC, g0C, toC(X), toC(U), toC(K))
            rs = np.asarray(rs); ib = int(np.argmin(rs)); r = float(rs[ib]); cand = toB(Us[ib])
          else:
            r = float(true_eval(QmC, g0C, x0C, toC(U))); cand = U
          T['true'] += time.perf_counter() - t0
          if r < r_inc:
            r_inc, u_inc, last_acc = r, toB(cand), it
            if its_ok is None and r_inc < 0.01:
              its_ok = ip_its + it; t_ok = time.perf_counter() - tic
          if mistrust:   # ratio test: the (feasible, smoothed-law) plan improves, the true law does not follow
            p = float(plan_goal(QmB, g0B, X))
            if P_rec is None:
              P_rec, R_rec = p, r
            else:
              if P_rec - p > tau * P_rec and r_inc < r0 and (R_rec - r) < eta * (P_rec - p) and it - last_change >= dwell:
                mis = True
              P_rec, R_rec = min(P_rec, p), min(R_rec, r)
          trace.append((it, sig, boosts, round(J, 5), round(r, 5), round(r_inc, 5), alpha, reg))
      else:
        conv = True
      if r_inc <= stop_tol:
        reason = 'done'; break
      if conv or mis or it - last_acc >= stall:
        why = 'mistrust' if mis else ('converged' if conv else 'stall')
        inacc = sig > sig_min * 1.0001 and abs(sgoal(u_inc, sig) - sgoal(u_inc, sig_min)) > kappa * r_inc
        if sig > sig_min * 1.0001 and (inacc or boosts >= max_boosts):
          sig = max(sig_min, sig * 0.1); mu = mu * mu_fac; events.append((why + '-sharpen', it, sig))
        elif boosts < max_boosts:
          boosts += 1; P = Pof(boosts); events.append((why + '-boost', it, boosts))
        elif cycle and n_cycle < cycle and warm == 'pip' and ip_its + it < total_budget:
          # the feasible phase is stuck at a local minimum short of the goal: re-explore with the lifted IP
          n_cycle += 1
          Xr, Cr = restart_point(u_inc, sig, restart)
          Sip, hand, its_c = explore(u_inc, Xr, Cr, sig, boosts, ip_cycle)
          ip_its += its_c; events.append(('cycle-' + hand, it, its_c))
          if hand == 'done':
            reason = 'done'; break
          X, U, C = start_point(Sip, sig, handoff_from)
          J = float(S._cost(X, U, C, toB(P), toB(jp.asarray(mu)))); reg = reg0
          last_acc = it; lam = jp.zeros((N, nx)); P_rec = None; last_change = it
          continue
        else:
          reason = 'exhausted'; break
        U = u_inc; X, C = restart_point(U, sig, restart); J = float(S._cost(X, U, C, toB(P), toB(jp.asarray(mu)))); reg = reg0
        last_acc = it; lam = jp.zeros((N, nx)); P_rec = None; last_change = it
    if handoff == 'done' or r_inc <= stop_tol:
      reason = 'done'
    t = time.perf_counter() - tic
    # end-of-run diagnostics of the returned plan (not timed): is a miss an optimization stop or a model mismatch?
    Pd = toB(P); mud = toB(jp.asarray(mu))
    Xd_min, Cd_min = sim(u_inc, sig_min)
    Xt = np.asarray(truem._rollout(x0C, toC(u_inc), jp.asarray(0.0))[0])
    diag = dict(sig=sig, mu=mu, boosts=boosts,
                plan_goal_sigmin=float(plan_goal(QmB, g0B, Xd_min)), plan_goal_sig=sgoal(u_inc, sig),
                term_cost=float(trans.terminal_cost(jp.asarray(np.asarray(Xd_min)[-1]), p_base)),
                barrier=float(jp.sum(jax.vmap(S.bar, (0, None))(Cd_min, mud))),
                true_vs_plan_state_gap=float(np.abs(Xt[-1] - np.asarray(Xd_min)[-1]).max()))
    if os.environ.get('SAVE_DIR'):
      os.makedirs(os.environ['SAVE_DIR'], exist_ok=True)
      np.savez(f"{os.environ['SAVE_DIR']}/{label}_{name}_{seed}.npz", us=np.asarray(u_inc))
    row = dict(task=name, label=label, seed=seed, true_goal=r_inc, true_ok=bool(r_inc < 0.01), it=it, ip_its=ip_its,
               its_ok=its_ok, t_ok=t_ok, reason=reason, handoff=handoff, time=t, diag=diag,
               timing={k_: round(v, 3) for k_, v in T.items()}, events=events, trace=trace, cfg=cfg)
    print(json.dumps({k_: v for k_, v in row.items() if k_ not in ('trace', 'cfg')}), flush=True)
    with open(out, 'a') as fo:
      fo.write(json.dumps(row) + '\n')
