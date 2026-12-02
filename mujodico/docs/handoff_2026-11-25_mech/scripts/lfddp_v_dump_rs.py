"""BENCH COPY (2026-11-23) of handoff_2026-11-22/scripts/lfddp_v.py: only changes = --kscale < 0 gives an open-loop LFDDP forward pass;
(2026-11-24) the saved plan npz also holds us_work, the final working plan of the best round (no change in behaviour)."""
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
import os, sys, json, time, dataclasses, threading
_PLOCK = threading.Lock()
if '--par-ls' in sys.argv and sys.argv[sys.argv.index('--par-ls') + 1] != '0':
  # parallel line search: several CPU "devices" (one per step size), set before jax is imported
  os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_force_host_platform_device_count=16').strip()
import numpy as np
import jax, jax.numpy as jp
_DUMP = os.environ.get('DUMP'); _DUMP_MAX = int(os.environ.get('DUMP_MAX_DDP', '0') or 0); _DREC = []; _DSEED = [None]
_DKINDS = set(os.environ.get('DUMP_KINDS', '').split(',')) - {''}   # 2026-11-26: e.g. ip,ddp0,ro (census only) for full runs
class _StopFirst(Exception): pass
_ITER_CAP = int(os.environ.get('ITER_CAP', '0') or 0)   # 2026-11-30 (handoff_2026-11-30_speed) opt-in hard cap on IP + LFDDP iterations per round (debug lane)
def _dump(kind, **kw):
  if not _DUMP: return
  if _DKINDS and kind not in _DKINDS: return
  sd_ = globals().get('seed', 0)
  if _DSEED[0] != sd_:
    _DSEED[0] = sd_; _DREC.clear()
  _DREC.append(dict(kind=kind, seed=sd_, **{k_: np.asarray(v_) for k_, v_ in kw.items()}))
  import pickle
  with open(_DUMP.format(seed=sd_), 'wb') as fh_: pickle.dump(_DREC, fh_)
H_ = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs'
sys.path.insert(0, H_ + '/handoff_2026-11-22/scripts')
sys.path.insert(0, H_ + '/handoff_2026-11-14/followup/scripts')
if '--face-ff' in sys.argv:   # planning-only per-face far-field contact candidates (trajopt/_src/face_ff.py)
  from mujodico.trajopt._src import transcriptions as _trx_ff
  _trx_ff.FACE_FF = dict(weight=float(sys.argv[sys.argv.index('--face-ff') + 1]))
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting, util


def _fine_class(cls, n):   # 2026-11-30 JUDGE_FINE: the task class at dt / n (horizon x n), registered once per process
  import bench_tasks as _BT
  nm = f'{cls.__name__}_jf{n}'
  if nm not in _BT.TASKS:
    attrs = {'DT': cls.DT / n}
    if hasattr(cls, 'HORIZON'):
      attrs['HORIZON'] = cls.HORIZON * n
    def __init__(self, seed=0, _c=cls):
      super(_F, self).__init__(seed)
      if os.environ.get('JF_TC') == '1':   # 2026-11-30 (pace session): contact-consistent judge -- refsafe clamps solref tc to
        import numpy as _np                # >= 2*dt, so dt/n would otherwise also stiffen every contact; floor tc at 2 * coarse dt
        _tc = 2 * _c.DT; _m = self.model
        for _nm in ('geom_solref', 'pair_solref', 'jnt_solref', 'dof_solref', 'eq_solref', 'tendon_solref_lim', 'tendon_solref_fri'):
          _a = getattr(_m, _nm, None)
          if _a is not None and _a.size:
            _p = _a[:, 0] > 0; _a[_p, 0] = _np.maximum(_a[_p, 0], _tc)
    attrs['__init__'] = __init__
    _F = type(nm, (cls,), attrs)
    _BT.register(_F)
  return _BT.TASKS[nm]
def _mu_class(cls, f):   # 2026-11-30 ENS_MU: the task with every non-table geom / pair friction (sliding) scaled by f (grip margin member)
  import bench_tasks as _BT
  nm = f'{cls.__name__}_mu{int(round(100 * f))}'
  if nm not in _BT.TASKS:
    def __init__(self, seed=0):
      super(_M, self).__init__(seed)
      _m = self.model
      for g_ in range(_m.ngeom):
        if _m.geom(g_).name != 'table':
          _m.geom_friction[g_, 0] *= f
      if _m.npair:
        _m.pair_friction[:, 0] *= f
    _M = type(nm, (cls,), {'__init__': __init__})
    _BT.register(_M)
  return _BT.TASKS[nm]
def _sub_class(cls, n):   # 2026-11-30 TRUE_SUB: the task at dt / n with the SAME horizon (controls held n substeps), tc floored
  import bench_tasks as _BT, numpy as _np
  nm = f'{cls.__name__}_sub{n}'
  if nm not in _BT.TASKS:
    def __init__(self, seed=0, _c=cls):
      super(_S, self).__init__(seed)
      _tc = 2 * _c.DT; _m = self.model
      for _nm in ('geom_solref', 'pair_solref', 'jnt_solref', 'dof_solref', 'eq_solref', 'tendon_solref_lim', 'tendon_solref_fri'):
        _a = getattr(_m, _nm, None)
        if _a is not None and _a.size:
          _p = _a[:, 0] > 0; _a[_p, 0] = _np.maximum(_a[_p, 0], _tc)
    _S = type(nm, (cls,), {'DT': cls.DT / n, '__init__': __init__})
    _BT.register(_S)
  return _BT.TASKS[nm]
import hard_tasks  # noqa
import extra_tasks  # noqa
from reloc_lms import LMS_KW
if os.environ.get('IP_TRACE') == '1':   # 2026-11-26 cube-corner diagnostics: per-iteration IP trace (ippas._record row) in the 'ip' dumps
  LMS_KW = dict(LMS_KW, record_trace=True)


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
    if os.environ.get('BAR_ROBOT') in ('1', '2'):   # '2': only robot - FREE-body (movable object) pairs (no robot - table)   # 2026-11-29 local: contact barrier only on contacts with an ACTUATED body
      # (robot-object discovery); passive object-object / object-environment pairs get no attraction (it pulled cube A
      # into B's side during transport).  Robot body = a body with an actuated joint, or a descendant of one.
      import mujoco as _mj
      _d = trx.mjx.make_data(mm, impl=mm.impl); _d = jax.jit(trx.mjx.fwd_position)(mm, _d)
      _geom = np.asarray(_d._impl.contact.geom)
      _act_j = {int(m.actuator_trnid[a_, 0]) for a_ in range(m.nu) if int(m.actuator_trntype[a_]) == 0}
      _rb = set()
      for b_ in range(m.nbody):
        c_ = b_
        while c_ > 0:
          if any(int(m.jnt_bodyid[j_]) == c_ for j_ in _act_j):
            _rb.add(b_); break
          c_ = int(m.body_parentid[c_])
      _keep = np.array([any(int(m.geom_bodyid[g_]) in _rb for g_ in _geom[i_]) for i_ in range(len(contacts))])
      if os.environ.get('BAR_ROBOT') == '2':
        _fb = {int(m.jnt_bodyid[j_]) for j_ in range(m.njnt) if int(m.jnt_type[j_]) == 0}
        _keep &= np.array([any(int(m.geom_bodyid[g_]) in _fb for g_ in _geom[i_]) for i_ in range(len(contacts))])
      G = G * _keep[:, None]
      print(f'BAR_ROBOT: barrier on {int(_keep.sum())} of {len(contacts)} contacts (robot bodies {sorted(_rb)})', flush=True)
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
        uh = jp.clip(u + alpha * kk + jp.where(kscale < 0, 0.0, jp.where(kscale > 0, alpha, 1.0)) * (KK @ (xh - x)), self.lb, self.ub)   # bench copy: kscale < 0 -> open-loop forward pass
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
    def tvlqr(A, B, Qd, R, PN):   # time-varying LQR gains about a plan (F5's projection weights)
      def step(Pm, inp):
        A_, B_ = inp
        K_ = -jp.linalg.solve(R + B_.T @ Pm @ B_, B_.T @ Pm @ A_)
        Pn = Qd + A_.T @ Pm @ (A_ + B_ @ K_)
        return 0.5 * (Pn + Pn.T), K_
      _, K = jax.lax.scan(step, PN, (A, B), reverse=True)
      return K
    self._tvlqr = jax.jit(tvlqr)

    def track_roll(x0, Xr, Ur, K, eps):   # closed-loop rollout of the smoothed law tracking (Xr, Ur) with gains K
      def step(x, inp):
        xr, ur, KK = inp
        e = eps
        u = jp.clip(ur + KK @ (x - xr), self.lb, self.ub)
        c = law(x, u, e)
        return f(x, jp.concatenate([u, c])), (x, u, c)
      xN, (X, U, C) = jax.lax.scan(step, x0, (Xr[:-1], Ur, K))
      return jp.concatenate([X, xN[None]]), U, C
    self._track = jax.jit(track_roll)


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
  kscale = opt('--kscale', 0.0)       # 1: scale the feedback term by alpha too (diagnostic); <0 (bench copy): no feedback in the forward pass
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
  handoff_from = opt('--handoff-from', 'auto', str)   # 2026-11-26 default A* (was iterate); iterate (gapped IP iterate) | incumbent | true
  restart = opt('--restart', 'sim', str)   # model-change restarts: sim (smoothed simulation of the incumbent's
                                           # controls) | true (incumbent's TRUE states, smoothed-law forces; gaps)
  cycle = opt('--cycle', 0, int)           # >0: when LFDDP exhausts its model changes short of the goal, re-explore
                                           # with the lifted IP from the incumbent (at most this many times)
  ip_cycle = opt('--ip-cycle', 40, int); total_budget = opt('--total-budget', 400, int)
  # fidelity cycles (two-sided model management): on exhaustion, re-explore from the incumbent at a COARSE level
  vcyc = opt('--vcycle', 0, int)            # 1: the cycle explores at sig0 * 10**j (j = consecutive unproductive cycles)
  v_up = opt('--v-up', 1, int)
  v_top = opt('--v-top', 0, int)            # tr: the trust region starts at sig0 * 10**v_top              # largest j (1: levels sig0 and 10 sig0)
  v_cap = opt('--v-cap', -1, int)           # IP cap of a coarse excursion (default warm_ip, as the first exploration)
  v_stall = opt('--v-stall', -1, int)       # IP stall count of a coarse excursion (default ip_stall)
  v_guard = opt('--v-guard', 1, int)        # ratio-test discovery guard per excursion (true law responded in THIS excursion)
  v_budget = opt('--v-budget', 0, int)      # extra iteration budget per cycle (added to total_budget)
  ip_ro = opt('--ip-readout', 'open', str)  # IP read-outs: open (open-loop replay of the IP controls) | lqr (also
                                            # TVLQR-tracked under the true law about the IP iterate; best of both)
  ip_ro_scope = opt('--ip-ro-scope', 'cycle', str)   # cycle: only in fidelity-cycle excursions | all
  v_level = opt('--v-level', 'fixed', str)    # fixed: cycle level sig0 * 10**j | acc: L* * 10**j, L* = the coarsest
                                             # level whose smoothing error at the incumbent is within kappa r* (the
                                             # sharpening test of the ladder, read in reverse)
  v_reset = opt('--v-reset', 'prod', str)    # prod: restart the model ladder at the cycle level only after a productive
                                             # excursion | always: a cycle = PLF's ladder re-run from the incumbent at sig_c
  prog_stall = opt('--prog-stall', 0, int)   # LFDDP stall = no tau-relative decrease of r* within --stall iterations
                                             # (0: any decrease resets the count; 1: after the first fidelity cycle; 2: always)
  v_bud_cycle = opt('--v-bud-cycle', 0, int)  # 1: the LFDDP budget ending short of the goal triggers a fidelity cycle
  v_restart = opt('--v-restart', None, str)  # start point of a coarse excursion: sim | true | auto (default: --restart)
  from_us = opt('--from-us', None, str)      # npz pattern with {seed}: start from these controls (the first exploration
                                             # then is a coarse excursion from that plan)
  nu_merit = opt('--nu-merit', 1e3)
  lpec = opt('--lpec', 0, int)          # >0: at most this many LPEC branch-step rounds when PLF-V ends short of the goal
  lpec_d0 = opt('--lpec-delta', 0.05)   # LPEC trust radius (controls, inf-norm); /2.5 after a step without tau-decrease (<= 2 in a row)
  ls_spec = opt('--ls-spec', 0, int)   # 1: speculative LFDDP attempts (backward at reg and 10 reg, both line searches at once)
  lpec_solver = opt('--lpec-solver', 'grb', str)   # grb: Gurobi MILP + QP | fast: Gurobi MILP + structured IP QP (lpec_fast)
  lpec_par = opt('--lpec-par', 1, int)
  lpec_par_lazy = opt('--lpec-par-lazy', 0, int)   # 1: run the first radius alone, the next ones concurrently after a rejection   # >1: the next k trust radii of the LPEC shrink sequence run as concurrent rounds
  lpec_start = opt('--lpec-start', 'coarse', str)   # coarse: an LPEC round starts with a coarse excursion | fine: LFDDP at sig_min
  v_local = opt('--v-local', 0, int)   # 1: fidelity-cycle excursions coarsen only the incumbent's contact-free stages (LFDDP)
  ro_overlap = opt('--ro-overlap', 0, int)   # 1: IP read-outs overlap the next IP chunk (same iterates)
  ip_hess = opt('--ip-hess', 1.0)        # lifted IP dynamics-curvature weight (0: Gauss-Newton on the dynamics)
  ip_hess_cyc = opt('--ip-hess-cycle', None)   # the same, in fidelity-cycle excursions only (default: --ip-hess)
  # 2026-11-26 exploration patience (handoff_2026-11-25_mech/HANDOFF_curvature_and_patience.md, workstream A); DEFAULT since
  # 2026-11-26 = A* (--ip-guard 1 --ip-cap-first 160 --handoff-from auto, gate GA2); V15 = --ip-guard 0 --ip-cap-first -1 --handoff-from iterate
  ip_guard_tau = opt('--ip-guard-tau', -1.0)   # 2026-11-26 (section 15): relative true-law improvement that counts as the first exploration's RESPONSE (default: --tau)
  ip_guard = opt('--ip-guard', 1, int)          # default 1 since 2026-11-26 (A*); A-1: first exploration: before the true law RESPONDED (r* < (1 - tau) r_start)
                                                # only the cap ends it; afterwards stall counted from the last tau-relative improvement
  ip_cap_first = opt('--ip-cap-first', 160, int) # default 160 since 2026-11-26 (A*; old: -1); A-2: cap of the first exploration only (default --warm-ip); A-4: its iterations
                                                # beyond --warm-ip are not counted in --total-budget
  ip_restart = opt('--ip-restart', 0, int)      # A-5: first exploration: IP stopped on its own before the cap, no response ->
                                                # restart from its iterate (fresh filter / barrier), at most 2 times
  # 2026-11-26 (HANDOFF_staged_exploration.md, workstream X) patient re-exploration: after round 0's LFDDP, if the run has NOT
  # responded meaningfully (r* > (1 - ip_guard_tau) r0), the next N cycles are re-explorations with the first-exploration rules
  # (guard_first, BLUR_SCHED stages, --ip-cap-first, first-exploration hand-off, fresh model ladder), then LFDDP as in round 0.
  reexplore = opt('--reexplore', 0, int)
  # 2026-11-27 (HANDOFF_collapse_and_restoration.md) shooting re-projection instead of the IP's restoration phase: in the first
  # exploration, when the lifted IP is found in restoration mode (or has stopped on its own) at a read-out, restart it from the
  # smoothed-law ROLLOUT of the controls of the last feasible read-out iterate (an exact trajectory of the stage's own planning
  # model; fresh filter and multipliers), at most N times.  The restoration phase keeps the dynamics rows hard and has never
  # been seen to return a feasible iterate on the cube (23 of 24 entries end in status 5).
  ip_reproject = opt('--ip-reproject', 0, int)
  reproj_tol = opt('--reproj-tol', 1e-2)
  reexplore_mode = opt('--reexplore-mode', 'c', str)   # a: zero controls, the OTHER curvature weight (1 <-> 0.5, alternating) |
                                                       # b: zero controls, same weight | c: smoothed simulation of the plan-best controls, same weight
  reexplore_exit = opt('--reexplore-exit', 0, int)     # FX-4: after N re-explorations without a response, stop (no cycles / LPEC)
  # 2026-11-27 (handoff_2026-11-27_diag, item 5) RESIDUAL EXPLORATION: when the model ladder is exhausted short of the goal,
  # run the dead-end test (deadend.py) on the incumbent's TRUE rollout; if its contact modes cannot remove most of the
  # residual, explore again from the incumbent with the first-exploration rules and a goal that keeps only the dominant
  # UNREACHABLE component (all other scored pose components frozen at the incumbent's values); the read-outs and the
  # incumbent keep the TRUE metric; after the hand-off the true goal returns (fresh ladder, as a re-exploration).  At most N.
  resid_ex = opt('--resid-ex', 0, int)
  # 2026-11-26 (workstream A, 8.2) effort scaling confined to discovery: in the first exploration (and re-explorations) the effort
  # weight of actuator i is scaled by rho_i = min(1, ip_mu / (A R_ii range_i^2)) (acquisition ratio >= A); true R from the hand-off on
  effort_amin = opt('--effort-amin', 0.0)
  effort_amax = opt('--effort-amax', 0.0)            # 2026-11-26 (D-2): also cap the acquisition ratio from above (R_ii x a_i / amax where a_i > amax)
  effort_act = opt('--effort-act', 'all', str)          # all | comma list of actuator indices the scaling may touch (E-A4 / FA-2)
  # --handoff-from (A-3) also: auto (incumbent if the true law responded in the first exploration, else the iterate) |
  # itersim (the iterate's controls re-simulated under the smoothed law at the hand-off level) | autosim (incumbent or itersim);
  # these apply to the FIRST hand-off from scratch; later hand-offs use the incumbent
  # (4) read-outs, (5) line search
  ro_every = opt('--ro-every', 1, int)
  par_ls = opt('--par-ls', 0, int)
  ls_mode = 'par' if par_ls else opt('--ls', 'batch', str)   # seq | batch | par
  cfg = {k_: v_ for k_, v_ in dict(locals()).items() if k_ in (
      'sig0', 'sig_min', 'kappa', 'stall', 'budget', 'stop_tol', 'max_boosts', 'vel_w', 'curv', 'readout', 'tol_d',
      'lin_dev', 'bf_dev', 'reg0', 'mu0', 'mu_fac', 'lm', 'kscale', 'sig_ddp', 'mistrust', 'tau', 'eta', 'warm',
      'warm_ip', 'ip_mu', 'ip_mumin', 'ip_stall', 'handoff_from', 'nu_merit', 'ro_every', 'ls_mode', 'dwell',
      'handoff_mucut', 'restart', 'cycle', 'ip_cycle', 'total_budget', 'vcyc', 'v_up', 'v_cap', 'v_stall', 'v_guard', 'v_budget', 'ip_ro', 'ip_ro_scope', 'v_restart', 'from_us', 'v_level', 'v_reset', 'prog_stall', 'v_bud_cycle', 'v_top', 'ip_hess', 'lpec', 'lpec_d0', 'ls_spec', 'lpec_solver', 'lpec_par', 'lpec_par_lazy', 'lpec_start', 'ro_overlap', 'v_local', 'ip_hess_cyc', 'ip_guard', 'ip_cap_first', 'ip_restart')}
  if reexplore:
    cfg.update(reexplore=reexplore, reexplore_mode=reexplore_mode, reexplore_exit=reexplore_exit)
  if resid_ex:
    cfg.update(resid_ex=resid_ex)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'handoff_2026-11-27_diag', 'scripts'))
    import deadend as _DE
  if effort_amin > 0 or effort_amax > 0:
    cfg.update(effort_amin=effort_amin, effort_amax=effort_amax, effort_act=effort_act)
  cfg['env'] = {k_: v_ for k_, v_ in os.environ.items() if k_.split('_')[0] in ('ROUND', 'VISC', 'SMOOTH', 'CLOSURE', 'SELECT', 'ROB', 'FULLLAW', 'LPEC', 'HOMO', 'PLAN', 'DOME')}   # 2026-11-25 patch settings
  a, b = (int(v) for v in rng_.split(':'))
  CPUS = jax.devices('cpu'); CPU = CPUS[0]; GPU = jax.devices()[0]
  DL = GPU if lin_dev == 'gpu' else CPU; DB = GPU if bf_dev == 'gpu' else CPU
  toL = lambda t: jax.device_put(t, DL); toB = lambda t: jax.device_put(t, DB); toC = lambda t: jax.device_put(t, CPU)
  toG = lambda t: jax.device_put(t, GPU)
  ALPHAS = tuple(float(v) for v in opt('--alphas', '1,0.5,0.25,0.1,0.03', str).split(','))
  _LMF = {1.0: 0.25, 0.5: 1.0, 0.25: 3.0, 0.1: 10.0, 0.03: 30.0}
  LMF = {a_: _LMF.get(a_, 0.25 if a_ >= 1.0 else min(30.0, 0.75 / a_)) for a_ in ALPHAS}
  S = None; SL = None
  for seed in ([int(v_) for v_ in os.environ['SEEDS'].split(',')] if os.environ.get('SEEDS') else range(a, b)):
    task = make_task(name, seed)
    if S is None:
      PHip = dict(smoothing=sig0, iters=10, hess=[ip_hess, 0, 0], mu_init=ip_mu, mu_min=ip_mumin)
      lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[PHip], max_iter=(max(10, max(warm_ip, ip_cap_first) + 10) if v_guard < 3 else max(total_budget, ip_cap_first + 10)), **LMS_KW)
      # 2026-11-30 (pace session) TRUE_SUB=n: the TRUE law (selection / acceptance rollouts) takes n physics substeps of dt/n per
      # control step (controls held), contacts kept at the coarse model (solref tc floored at 2 * coarse dt).  The planning model,
      # horizon and control grid are unchanged.  Pair with JUDGE_FINE=2n (judge at twice the substep resolution).
      _tsub = int(os.environ.get('TRUE_SUB', '0') or 0)
      def _sub_task(t_):
        if _tsub <= 1: return t_
        return _sub_class(type(t_), _tsub)(seed)
      truem = IppasLiftedMultipleShooting(_sub_task(task))
      if _tsub > 1:
        _ts0 = truem.transcription.true_step
        def _ts_sub(x, u, contact_smoothing=None, _f=_ts0, _n=_tsub):
          cf = None
          for _ in range(_n):
            x, cf = _f(x, u, contact_smoothing)
          return x, cf
        truem.transcription.true_step = _ts_sub
        print(f'TRUE_SUB: true law dt {task.model.opt.timestep} as {_tsub} substeps of {truem.task.model.opt.timestep if hasattr(truem, "task") else task.model.opt.timestep / _tsub}', flush=True)
      lms_d = lms
      if os.environ.get('ROUND_SPLIT') == '1':   # 2026-11-26 B-ii phase split: LFDDP (and LPEC) on a second planning model whose
        # far-field margin carries a +1e-9 marker; round_patch.blur_of gives it the TRUE normals, the lifted IP keeps the blur
        lms_d = IppasLiftedMultipleShooting(task, smoothing_schedule=[PHip], max_iter=(max(10, max(warm_ip, ip_cap_first) + 10) if v_guard < 3 else max(total_budget, ip_cap_first + 10)),
                                            **dict(LMS_KW, far_field_margin=LMS_KW['far_field_margin'] + 1e-9))
        print('ROUND_SPLIT: LFDDP model far-field margin', LMS_KW['far_field_margin'] + 1e-9, flush=True)
      S = LFDDP(task, lms_d, vel_w=vel_w, curv=curv, clear_w=opt('--clear-w', None, float),
                clear_margin=opt('--clear-margin', 0.0))
      trans = lms.transcription
      qidx = list(task.quaternion_w_idxs)
      if warm == 'pip':
        from hs_export import ExportedHomotopyIpPas   # HomotopyIpPas with an on-disk export of its traced loop
        HS = ExportedHomotopyIpPas(lms.solver)
        if os.environ.get('BLUR_SCHED'):   # 2026-11-26 BLUR_SCHED=W_hi:K -- first exploration on a planning model with normal blur
          # W_hi (far-field margin marker +2e-9, round_patch.blur_of) until IP it K, then on the run's model (ROUND_G)
          lms_hi = IppasLiftedMultipleShooting(task, smoothing_schedule=[PHip], max_iter=(max(10, max(warm_ip, ip_cap_first) + 10) if v_guard < 3 else max(total_budget, ip_cap_first + 10)),
                                               **dict(LMS_KW, far_field_margin=LMS_KW['far_field_margin'] + 2e-9))
          HS_hi = ExportedHomotopyIpPas(lms_hi.solver); trans_hi = lms_hi.transcription
          print('BLUR_SCHED:', os.environ['BLUR_SCHED'], 'early model margin', LMS_KW['far_field_margin'] + 2e-9, flush=True)
          HS_mid = None; _MID = []
          if os.environ.get('RAMP_MODEL') and ',' in os.environ['RAMP_MODEL']:   # 2026-11-28 multi-stage ramp: RAMP_MODEL=A,B,..
            # (markers +3e-9, +4e-9, ...; support_patch maps marker 3+i to model i), RAMP_N=n or n1,n2,..
            _rms = os.environ['RAMP_MODEL'].split(','); _rns = os.environ.get('RAMP_N', '100').split(',')
            _rns = (_rns * len(_rms))[:len(_rms)] if len(_rns) == 1 else _rns
            for i_, (rm_, rn_) in enumerate(zip(_rms, _rns)):
              lm_ = IppasLiftedMultipleShooting(task, smoothing_schedule=[PHip], max_iter=(max(10, max(warm_ip, ip_cap_first) + 10) if v_guard < 3 else max(total_budget, ip_cap_first + 10)),
                                                **dict(LMS_KW, far_field_margin=LMS_KW['far_field_margin'] + (3 + i_) * 1e-9))
              _MID.append((ExportedHomotopyIpPas(lm_.solver), lm_, lm_.transcription, int(rn_)))
              print('RAMP stage', i_, rm_, rn_, 'its', flush=True)
            HS_mid, lms_mid, trans_mid = _MID[0][0], _MID[0][1], _MID[0][2]
          elif os.environ.get('RAMP_MODEL'):   # 2026-11-27 (nx) mass ramp: a middle stage on RAMP_MODEL (marker +3e-9, same blur as
            # stage 1; support_patch builds it from RAMP_MODEL) for RAMP_N iterations between stage 1 and stage 2
            lms_mid = IppasLiftedMultipleShooting(task, smoothing_schedule=[PHip], max_iter=(max(10, max(warm_ip, ip_cap_first) + 10) if v_guard < 3 else max(total_budget, ip_cap_first + 10)),
                                                  **dict(LMS_KW, far_field_margin=LMS_KW['far_field_margin'] + 3e-9))
            HS_mid = ExportedHomotopyIpPas(lms_mid.solver); trans_mid = lms_mid.transcription
            _MID = [(HS_mid, lms_mid, trans_mid, int(os.environ.get('RAMP_N', '100')))]
            print('RAMP: middle model', os.environ['RAMP_MODEL'], 'for', os.environ.get('RAMP_N', '100'), 'its, margin', LMS_KW['far_field_margin'] + 3e-9, flush=True)
      truem.rollout(task.x_0, np.zeros((task.horizon, task.nu)), 0.0)
      _troll = truem._rollout
      _true_step = truem.transcription.true_step
      # 2026-11-30 (handoff_2026-11-30_allegro) JUDGE_FINE=n: the true-law judge ALSO rolls every candidate's controls out
      # open-loop at dt/n (each control held n fine steps) and keys it by the WORSE of the two outcomes.  Coarse-dt artifacts
      # (tools launched at 30-160 m/s, bodies sinking through the table, grasps that hold only under the exact dt-0.04 dynamics)
      # fail the fine rollout; firm grasps pass (scripted witnesses transfer dt 0.04 -> 0.02 within 0.002).  Planning unchanged.
      _jf = int(os.environ.get('JUDGE_FINE', '0') or 0)
      _jfr = os.environ.get('JUDGE_FINE_ROBOT', '1') != '0'
      _jfp = os.environ.get('JUDGE_FINE_POSE', '0') == '1'; _nq = int(task.model.nq)
      _jl = float(os.environ.get('JUDGE_FINE_LAM', '1') or 1)   # key = coarse + LAM * relu(fine - coarse); 1 = max (default)
      if _jf > 1:
        _fcls = _fine_class(type(task), _jf); task_f = _fcls(seed)
        assert task_f.horizon == _jf * task.horizon and abs(task_f.model.opt.timestep * _jf - task.model.opt.timestep) < 1e-12, \
          ('JUDGE_FINE: fine task mismatch', task_f.horizon, task.horizon, task_f.model.opt.timestep)
        truem_f = IppasLiftedMultipleShooting(task_f)
        truem_f.rollout(task_f.x_0, np.zeros((task_f.horizon, task_f.nu)), 0.0)
        _troll_f = truem_f._rollout
        print(f'JUDGE_FINE: dt {task.model.opt.timestep} -> {task_f.model.opt.timestep}, horizon {task.horizon} -> {task_f.horizon}', flush=True)
      # 2026-11-30 ENS_MU=f (ensemble judge, framework test 1): the key is ALSO the worst with every non-table friction x f (rolled out
      # at the planning dt).  Combined with JUDGE_FINE (+ JF_TC=1) the key = max(coarse, dt/n tc-pinned, low friction).  Unset: unchanged.
      _emu = float(os.environ.get('ENS_MU', '0') or 0)
      if _emu > 0:
        _mcls = _mu_class(type(task), _emu); truem_mu = IppasLiftedMultipleShooting(_mcls(seed))
        truem_mu.rollout(task.x_0, np.zeros((task.horizon, task.nu)), 0.0); _troll_mu = truem_mu._rollout
        print(f'ENS_MU: low-friction member x{_emu}', flush=True)
      _ens = (_jf > 1) or (_emu > 0)
      _sc = lambda Q, g, x: jp.where(jp.all(jp.isfinite(x)), util.state_cost(Q, g, x, qidx), jp.inf)
      # 2026-11-29 (handoff_2026-11-29_tools) VGUARD=1: physical-validity guard in the true-law judge.  A rollout is INVALID if
      # any free body (freejoint object / tool) ever leaves |x|, |y| <= VG_XY (0.5 m) or z <= VG_Z (0.5 m), or exceeds the
      # linear speed VG_V (3 m/s): the true law admits robot-triggered blow-ups that launch tools at 30-160 m/s and score.
      # Invalid rollouts get key + VG_PEN (10, above every start metric), so they are never accepted as incumbent / solve; the
      # row reports valid=False.  Unset / 0: unchanged.
      _vg = os.environ.get('VGUARD', '0') == '1'
      _vg_xy, _vg_z, _vg_v = (float(os.environ.get(k_, d_)) for k_, d_ in (('VG_XY', '0.5'), ('VG_Z', '0.5'), ('VG_V', '3')))
      _vg_pen = float(os.environ.get('VG_PEN', '10'))
      # 2026-11-30 VG_W (rad/s, default inf = off): also cap free-body ANGULAR speed.  The dt-0.02 true law can spin a light
      # tool/object up from rest in one step (spatula-flip 'solves': toast 0 -> 40 rad/s off a resting blade contact; at dt/4 the
      # same controls do nothing) -- linear speed stays < 1 m/s so VG_V does not see it.
      _vg_w = float(os.environ.get('VG_W', 'inf'))
      _vgp = jp.asarray([int(task.model.jnt_qposadr[j_]) for j_ in range(task.model.njnt) if task.model.jnt_type[j_] == 0], int)
      _vgv = jp.asarray([task.model.nq + int(task.model.jnt_dofadr[j_]) for j_ in range(task.model.njnt) if task.model.jnt_type[j_] == 0], int)
      _vg = _vg and _vgp.shape[0] > 0
      def _viol(x):   # > 0 iff the state violates the guard (per state; take the max over a rollout)
        if _vgp.shape[0] == 0:
          return jp.asarray(-1.0)
        p_ = jp.stack([x[_vgp + i_] for i_ in range(3)], 1); v_ = jp.stack([x[_vgv + i_] for i_ in range(3)], 1)
        w_ = jp.stack([x[_vgv + 3 + i_] for i_ in range(3)], 1)
        return jp.maximum(jp.maximum(jp.max(jp.abs(p_[:, :2])) - _vg_xy, jp.max(p_[:, 2]) - _vg_z),
                          jp.maximum(jp.max(jp.sqrt(jp.sum(v_ * v_, 1))) - _vg_v,
                                     (jp.max(jp.sqrt(jp.sum(w_ * w_, 1))) - _vg_w) / _vg_w * _vg_v if np.isfinite(_vg_w) else -1.0))
      def _vpen(vmax):
        return jp.where(vmax > 0, _vg_pen, 0.0) if _vg else 0.0
      # 2026-11-30 HGUARD=1 (user: "fix the held-tool end condition so it can't be gamed"): for tasks that declare HELD_TOOL, the
      # tool counts as held only if NOTHING but the robot pushes on it over the end window: the total true-law contact force between
      # the tool and every non-robot body (table, fixtures, targets) over the last max(HELD_SEL, 1) steps must stay <= HG_F (0.02 N).
      # Tipped / propped / leaning / dropped tools fail whatever their origin height (scripts/held_check.py).  Violations get + VG_PEN
      # like VGUARD; rows report held_force / held_ok.  Unset: unchanged.
      # 2026-11-30 23:30 PGUARD=1 (the mirror, "placed"): for tasks that declare PLACED_OBJ, the ROBOT's contact force on the object
      # over the end window must be <= HG_F: the object ends resting on its support with the hand off it (same machinery, robot mask).
      _hg_mode = 'held' if (os.environ.get('HGUARD', '0') == '1' and getattr(task, 'HELD_TOOL', None)) else (
                 'placed' if (os.environ.get('PGUARD', '0') == '1' and getattr(task, 'PLACED_OBJ', None)) else None)
      _hg = _hg_mode is not None
      if _hg:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'handoff_2026-11-30_allegro', 'scripts'))
        import held_check as _HC
        _hg_obj = task.HELD_TOOL if _hg_mode == 'held' else task.PLACED_OBJ
        _hgm_np, _hgp = _HC.support_mask(task, _hg_obj, int(truem.transcription.nw - task.nu), robot=(_hg_mode == 'placed'))
        _hgm = jp.asarray(_hgm_np, jp.float64); _hg_f = float(os.environ.get('HG_F', '0.02'))
        _hg_k = max(int(os.environ.get('HELD_SEL', '0') or 0), 1)
        print(f'{"HGUARD" if _hg_mode == "held" else "PGUARD"}: {_hg_mode} object {_hg_obj}, {int(_hgm_np.sum())} force components '
              f'({len(_hgp)} contacts), window {_hg_k}, limit {_hg_f} N', flush=True)
      def _hforce(CF_):   # max over the end window of the total |force| on the tool from non-robot bodies
        return jp.max(jp.sum(jp.abs(CF_[-_hg_k:, :_hgm.shape[0]]) * _hgm, axis=1)) if _hg else jp.asarray(0.0)
      def _hpen(f_):
        return jp.where(f_ > _hg_f, _vg_pen, 0.0) if _hg else 0.0
      if _vg:
        print(f'VGUARD: free bodies {_vgp.shape[0]}, |xy| <= {_vg_xy} m, z <= {_vg_z} m, speed <= {_vg_v} m/s, ang speed <= {_vg_w} rad/s, penalty {_vg_pen}', flush=True)
      # 2026-11-25 SELECT=cost (HANDOFF_reliability.md E-R1): among SOLVED plans (metric < 0.01) prefer the lower TRUE
      # trajectory cost J = sum_k [task stage cost + SEL_JV |actuated joint vel|^2 + SEL_OV relu(|v_obj| - SEL_VMAX)^2];
      # key = metric if unsolved, else 0.005 + 0.005 J / (J + SEL_J0) in [0.005, 0.01) -- every 'lower is better'
      # comparison then selects by J among solved plans, and a solved run keeps optimizing (key > stop_tol).
      _sel = os.environ.get('SELECT', '') == 'cost'
      _m = task.model
      _jv = jp.asarray(sorted({_m.nq + int(_m.jnt_dofadr[int(_m.actuator_trnid[i_, 0])]) for i_ in range(_m.nu)}), int)
      _ov = jp.asarray([_m.nq + int(_m.jnt_dofadr[j_]) for j_ in range(_m.njnt) if _m.jnt_type[j_] == 0], int)
      _Qst = jp.asarray(task.Q); _gst = jp.asarray(task.x_goal)
      _sjv = float(os.environ.get('SEL_JV', '1')); _sov = float(os.environ.get('SEL_OV', '10'))
      _svm = float(os.environ.get('SEL_VMAX', '0.3')); _sj0 = float(os.environ.get('SEL_J0', '30'))
      def _jstep(x):
        c = util.state_cost(_Qst, _gst, x, qidx) + _sjv * jp.sum(x[_jv] ** 2)
        if _ov.shape[0]:
          v_ = jp.stack([x[_ov + i_] for i_ in range(3)], 1)
          c = c + _sov * jp.sum(jp.maximum(jp.sqrt(jp.sum(v_ * v_, 1) + 1e-12) - _svm, 0.0) ** 2)
        return c
      def _key(Q, g, xN, J, held=None):
        r_ = _sc(Q, g, xN) if held is None else held
        if not _sel:
          return r_
        return jp.where(r_ < 0.01, 0.005 + 0.005 * J / (J + _sj0), r_)
      # 2026-11-28 (handoff_2026-11-28_fixes, fix 1) HELD_SEL=K: the true-law key of every candidate is the HELD metric =
      # max of the success metric over the last K+1 states (the goal must be held for K*dt), not the final state's metric:
      # incumbent selection, stop test and the reported true_goal all use it.  Unset / 0: unchanged.
      _hk = int(os.environ.get('HELD_SEL', '0') or 0)
      _NH = int(task.horizon)
      # 2026-11-28 HELD_ROBOT=1: the held metric also requires the robot at rest: per state metric + sum_j c_j qvel_j^2 over
      # the actuated joints (c = 1 slide, 0.1 hinge: the at-rest goal's weights)
      _hr = os.environ.get('HELD_ROBOT', '0') == '1'
      _hjd, _hjw = [], []
      for a_ in range(task.model.nu):
        j_ = int(task.model.actuator_trnid[a_, 0])
        if int(task.model.jnt_type[j_]) in (2, 3):
          _hjd.append(task.model.nq + int(task.model.jnt_dofadr[j_])); _hjw.append(1.0 if int(task.model.jnt_type[j_]) == 2 else 0.1)
      _hjd = jp.asarray(_hjd, int); _hjw = jp.asarray(_hjw)
      def _sch(Q, g, x):
        return _sc(Q, g, x) + (jp.sum(_hjw * x[_hjd] ** 2) if _hr else 0.0)
      def _fkey(Q, g, x0_, us_):   # JUDGE_FINE key: same metric (held if HELD_SEL) on the coarse grid of the fine rollout
        Xf, _ = _troll_f(x0_, jp.repeat(us_, _jf, axis=0), jp.asarray(0.0))
        X_ = Xf[::_jf]
        _fs = _sch if _jfr else _sc   # JUDGE_FINE_ROBOT=0: the task metric held, without the robot-at-rest selection term
        if _jfp:   # JUDGE_FINE_POSE=1: pose part only (positions / orientations; no at-rest velocities, no robot term)
          Q = Q.at[_nq:, :].set(0.0).at[:, _nq:].set(0.0); _fs = _sc
        r_ = jp.max(jax.vmap(lambda x_: _fs(Q, g, x_))(X_[-_hk - 1:])) if _hk > 0 else _sc(Q, g, X_[-1])
        return r_ + (_vpen(jp.max(jax.vmap(_viol)(Xf))) if _vg else 0.0)
      def _mukey(Q, g, x0_, us_):   # ENS_MU member key: same held metric (as JUDGE_FINE's choice of terms) at the planning dt, low friction
        X_, _ = _troll_mu(x0_, us_, jp.asarray(0.0))
        _fs = _sch if _jfr else _sc
        if _jfp:
          Q = Q.at[_nq:, :].set(0.0).at[:, _nq:].set(0.0); _fs = _sc
        r_ = jp.max(jax.vmap(lambda x_: _fs(Q, g, x_))(X_[-_hk - 1:])) if _hk > 0 else _sc(Q, g, X_[-1])
        return r_ + (_vpen(jp.max(jax.vmap(_viol)(X_))) if _vg else 0.0)
      def _ekey(Q, g, x0_, us_):   # ensemble member key = worst member
        ks = ([_fkey(Q, g, x0_, us_)] if _jf > 1 else []) + ([_mukey(Q, g, x0_, us_)] if _emu > 0 else [])
        return ks[0] if len(ks) == 1 else jp.maximum(ks[0], ks[1])
      @jax.jit
      def true_eval(Q, g, x0, us):
        X, CF_ = _troll(x0, us, jp.asarray(0.0))
        J = jp.sum(jax.vmap(_jstep)(X[1:])) if _sel else 0.0
        P = (_vpen(jp.max(jax.vmap(_viol)(X))) if _vg else 0.0) + (_hpen(_hforce(CF_)) if _hg else 0.0)
        if _hk > 0:
          k_ = _key(Q, g, X[-1], J, jp.max(jax.vmap(lambda x_: _sch(Q, g, x_))(X[-_hk - 1:]))) + P
        else:
          k_ = _key(Q, g, X[-1], J) + P
        return (k_ + _jl * jp.maximum(_ekey(Q, g, x0, us) - k_, 0.0)) if _ens else k_
      @jax.jit
      def true_fine(Q, g, x0, us):   # JUDGE_FINE read-out for the row
        return _fkey(Q, g, x0, us) if _jf > 1 else jp.asarray(-1.0)
      @jax.jit
      def true_mu(Q, g, x0, us):   # ENS_MU read-out for the row
        return _mukey(Q, g, x0, us) if _emu > 0 else jp.asarray(-1.0)
      @jax.jit
      def true_metric(Q, g, x0, us):   # the plain success metric (final reporting under SELECT=cost)
        X, CF_ = _troll(x0, us, jp.asarray(0.0))
        return _sc(Q, g, X[-1]) + (_vpen(jp.max(jax.vmap(_viol)(X))) if _vg else 0.0) + (_hpen(_hforce(CF_)) if _hg else 0.0)
      @jax.jit
      def true_held(x0, us):   # HGUARD read-out for the row: support force on the tool over the end window (N; -1 when off)
        X, CF_ = _troll(x0, us, jp.asarray(0.0))
        return _hforce(CF_) if _hg else jp.asarray(-1.0)
      @jax.jit
      def true_valid(x0, us):   # VGUARD read-out for the row: max violation over the rollout (<= 0: valid)
        X, _ = _troll(x0, us, jp.asarray(0.0))
        return jp.max(jax.vmap(_viol)(X))
      def _true_one(s, Q, g, Xp, Up, K):
        """true-law rollout with gains s*K about the plan (s = 0: open loop)"""
        def body(c, k):
          x, J, H, V, F = c
          u = jp.clip(Up[k] + s * (K[k] @ (x - Xp[k])), S.lb, S.ub)
          xn, cf_ = _true_step(x, u, jp.asarray(0.0))
          if _hg:       # HGUARD: running max support force on the tool over the end window
            F = jp.where(k >= Up.shape[0] - _hg_k, jp.maximum(F, jp.sum(jp.abs(cf_[:_hgm.shape[0]]) * _hgm)), F)
          if _hk > 0:   # held metric: running max over the states k + 1 >= N - K
            H = jp.where(k + 1 >= Up.shape[0] - _hk, jp.maximum(H, _sch(Q, g, xn)), H)
          if _vg:       # VGUARD: running max violation
            V = jp.maximum(V, _viol(xn))
          return (xn, J + (_jstep(xn) if _sel else 0.0), H, V, F), u
        (xN, J, H, V, F), Ua = jax.lax.scan(body, (Xp[0], jp.asarray(0.0), jp.asarray(0.0), jp.asarray(-1.0), jp.asarray(0.0)), jp.arange(Up.shape[0]))
        k_ = _key(Q, g, xN, J, H if _hk > 0 else None) + (_vpen(V) if _vg else 0.0) + (_hpen(F) if _hg else 0.0)
        return ((k_ + _jl * jp.maximum(_ekey(Q, g, Xp[0], Ua) - k_, 0.0)) if _ens else k_), Ua
      true_both = jax.jit(jax.vmap(_true_one, in_axes=(0, None, None, None, None, None)))   # fused: open + feedback
      true_one = jax.jit(_true_one)
      par_ro = ls_mode == 'par' and len(CPUS) >= 7
      plan_goal = jax.jit(lambda Q, g, X: _sc(Q, g, X[-1]))
      if os.environ.get('PLF_FN_EXPORT', '1') != '0' and getattr(lms.solver, 'export_key', None) and lms.solver.export_dir:
        # serve the driver's jitted functions from on-disk exports (tracing/lowering once across processes)
        import hashlib
        from hs_export import ExportedJit
        _fk = hashlib.sha256('|'.join((lms.solver.export_key, getattr(truem.solver, 'export_key', '') or '',
                                       hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
                                       repr((vel_w, curv, opt('--clear-w', None, float), opt('--clear-margin', 0.0), qidx, _hk, _hr, _vg, _vg_xy, _vg_z, _vg_v, (_vg_pen if not np.isfinite(_vg_w) else (_vg_pen, _vg_w)), _jf, _jl, _jfr, _jfp, int(os.environ.get("TRUE_SUB", "0") or 0), os.environ.get("JF_TC")) + ((('ENS_MU', _emu),) if _emu > 0 else ()) + ((('HGUARD', _hg_f, _hg_k) + (('placed',) if _hg_mode == 'placed' else ()),) if _hg else ())))
                                      ).encode()).hexdigest()
        _xd = lms.solver.export_dir
        for _n in ('_lin', '_bwd', '_fwd', '_fwd_b', '_cost', '_roll', '_forces', '_tvlqr', '_track'):
          setattr(S, _n, ExportedJit(getattr(S, _n), 'S' + _n, _fk, _xd))
        true_eval = ExportedJit(true_eval, 'true_eval', _fk, _xd); true_both = ExportedJit(true_both, 'true_both', _fk, _xd)
        true_one = ExportedJit(true_one, 'true_one', _fk, _xd); plan_goal = ExportedJit(plan_goal, 'plan_goal', _fk, _xd)
      # 2026-11-25 SELECT=robust (HANDOFF_model_homotopy.md E-D3): a SOLVED candidate (plain metric < 0.01) gets the key
      # 0.002 + 0.09 r if its open-loop true rollout also solves under all 6 constant pushes +-ROB_ALPHA m g on the scored
      # object (rho = 1; below --stop-tol, the run ends), else 0.005 + 0.004 (1 - rho) + 0.09 r (< 0.01: the run continues
      # at most ROB_EXTRA iterations after the first plain solve).  Unsolved candidates keep the plain metric.
      _rob = os.environ.get('SELECT', '') == 'robust'
      if _rob:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
        from robust_judge import RobustJudge
        _RJ = RobustJudge(task, os.environ.get('ROB_OBJ', 'cubeA')); _RF = jp.asarray(_RJ.forces(float(os.environ.get('ROB_ALPHA', '0.1'))))
        _rob_n = [0]
        def _rho(Q, g, x0_, us_):
          _rob_n[0] += 1
          return float(np.mean(np.asarray(_RJ._metrics(toC(x0_), toC(us_), toC(_RF), toC(Q), toC(g))) < 0.01))
        def _rkey(r, Q, g, x0_, us_):
          r = float(r)
          if r >= 0.01:
            return r
          rho_ = _rho(Q, g, x0_, us_)
          return (0.002 if rho_ >= 1.0 else 0.005 + 0.004 * (1.0 - rho_)) + 0.09 * r
        _te0, _tb0, _to0 = true_eval, true_both, true_one
        def true_eval(Q, g, x0_, us_):
          return _rkey(_te0(Q, g, x0_, us_), Q, g, x0_, us_)
        def true_both(sv_, Q, g, Xp, Up, K):
          rs_, Us_ = _tb0(sv_, Q, g, Xp, Up, K); rs_ = np.array(rs_, float)
          for i_ in range(len(rs_)):
            rs_[i_] = _rkey(rs_[i_], Q, g, Xp[0], Us_[i_])
          return rs_, Us_
        def true_one(s_, Q, g, Xp, Up, K):
          r_, Ua_ = _to0(s_, Q, g, Xp, Up, K)
          return _rkey(r_, Q, g, Xp[0], Ua_), Ua_
    else:
      lms.update(task); truem.update(_sub_task(task))
      if _jf > 1:
        truem_f.update(_fcls(seed))
      if _emu > 0:
        truem_mu.update(_mcls(seed))
      if lms_d is not lms:
        lms_d.update(task)
      if _rob:
        _RJ = RobustJudge(task, os.environ.get('ROB_OBJ', 'cubeA'))
    Qm = jp.asarray(getattr(task, 'metric_Q', task.Q)); g0 = jp.asarray(task.x_goal); x0 = jp.asarray(task.x_0)
    QmC, g0C, x0C = toC(Qm), toC(g0), toC(x0); x0B = toB(x0); QmB, g0B = toB(Qm), toB(g0)
    N, nu, nx = S.N, S.nu, S.nx
    p_base = trans.params
    # 2026-11-24 HOMOTOPY over the smoothing ladder (env HOMO_P > 0): params.aux_w = clip((sig / HOMO_SREF) ** HOMO_P, 1,
    # HOMO_MAX) multiplies the auxiliary stage-cost terms (closure patch): strong at coarse levels, 1 at sig <= HOMO_SREF.
    # Task cost and contact barrier unchanged.  aux_w is always an array (a float/array mix would retrace the jits).
    _homo_p = float(os.environ.get('HOMO_P', '0') or 0); _homo_sref = float(os.environ.get('HOMO_SREF', '0.01'))
    _homo_max = float(os.environ.get('HOMO_MAX', '100'))
    def _auxw(sig_):
      if _homo_p <= 0 or sig_ is None:
        return 1.0
      return float(min(max((sig_ / _homo_sref) ** _homo_p, 1.0), _homo_max))
    def Pof(boosts, sig_=None):
      return dataclasses.replace(p_base, Qf=p_base.Qf * 10.0 ** boosts if boosts else p_base.Qf, aux_w=jp.asarray(_auxw(sig_)))
    _rho_eff = None
    if effort_amin > 0 or effort_amax > 0:   # workstream A: exploration-only effort scaling (per actuator, from the model's control range)
      _Rd = np.diag(np.asarray(p_base.R)); _cr = np.asarray(task.model.actuator_ctrlrange); _rng = _cr[:, 1] - _cr[:, 0]
      _acq = ip_mu / (np.maximum(_Rd, 1e-12) * np.maximum(_rng, 1e-9) ** 2)
      _rho_eff = np.minimum(1.0, _acq / effort_amin) if effort_amin > 0 else np.ones_like(_acq)
      if effort_amax > 0:
        _rho_eff = np.where(_acq > effort_amax, _acq / effort_amax, _rho_eff)
      if effort_act != 'all':
        _keep = np.ones_like(_rho_eff, bool); _keep[[int(v_) for v_ in effort_act.split(',')]] = False; _rho_eff[_keep] = 1.0
      print('EFFORT rho', np.round(_rho_eff, 4).tolist(), 'acq', np.round(ip_mu / (np.maximum(_Rd, 1e-12) * _rng ** 2), 3).tolist(), flush=True)
      _rho_M = jp.asarray(np.sqrt(np.outer(_rho_eff, _rho_eff)))
    _zex_M = None
    if float(os.environ.get('ZEX_K', '0') or 0) > 0:   # 2026-11-27 (nx, C-1): z-heavy cost in discovery explorations only: the
      # stage and terminal weight of the object's free-joint z (joint ZEX_JOINT, default cubeA) x ZEX_K; true weights afterwards
      _zm = task.model; _za = int(_zm.jnt_qposadr[_zm.joint(os.environ.get('ZEX_JOINT', 'cubeA')).id]) + 2
      _zv = np.ones(np.asarray(p_base.Q).shape[0]); _zv[_za] = np.sqrt(float(os.environ['ZEX_K']))
      _zex_M = jp.asarray(np.outer(_zv, _zv))
      print('ZEX: object z weight x', os.environ['ZEX_K'], 'in discovery, state index', _za, flush=True)
    _resgoal = [None]   # item 5: goal of a residual exploration (None = the task's goal)
    def Pex(boosts, sig_=None):   # parameters of a discovery exploration (first exploration / re-exploration)
      P_ = Pof(boosts, sig_)
      if _resgoal[0] is not None:
        P_ = dataclasses.replace(P_, x_goal=_resgoal[0])
      if _zex_M is not None:
        P_ = dataclasses.replace(P_, Q=P_.Q * _zex_M, Qf=P_.Qf * _zex_M)
      return P_ if _rho_eff is None else dataclasses.replace(P_, R=P_.R * _rho_M)
    T = dict(ip=0.0, lin=0.0, bwd=0.0, fwd=0.0, true=0.0, xfer=0.0, ro=0.0, n_bwd=0, n_ls=0)
    def tg(us):
      t0 = time.perf_counter(); r = float(true_eval(QmC, g0C, x0C, toC(us))); T['true'] += time.perf_counter() - t0
      return r
    def sim(us, sig):
      return S._roll(x0B, toB(us), toB(jp.asarray(S.base * sig)))
    def sgoal(us, sig):
      return float(plan_goal(QmB, g0B, sim(us, sig)[0]))
    tic = time.perf_counter()
    U_from = None if from_us is None else np.asarray(np.load(from_us.format(seed=seed))['us'])
    lp_log = []; lp_D = lpec_d0; lp_shrink = 0; best = None; tot_it = 0; tot_ip = 0; lp_step = None
    _lp_probe = int(os.environ.get('LPEC_PROBE', '0') or 0)
    _rob_extra = int(os.environ.get('ROB_EXTRA', '200'))
    _lp_stall_max = int(os.environ.get('LPEC_STALL', '0') or 0)   # E-L3: in-ladder LPEC steps per round
    _LPI = {}
    def _inner_lp(us, D):
      if 'f' not in _LPI:
        if os.environ.get('LPEC_EXT') == '1':
          sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
          from lpec_step_ext import make_lpec as _mk
        else:
          from lpec_step import make_lpec as _mk
        _LPI['f'] = _mk(task, S, truem, lms_d)
      return _LPI['f'](us, D)
    _lp_mode = os.environ.get('LPEC_PROBE_MODE', 'abs'); _lp_win = int(os.environ.get('LPEC_PROBE_WIN', '150'))
    _RPF = {}
    def _rp_fns(trx_):   # rollout and constraint defect of ONE planning transcription (the IP stage's own model)
      if id(trx_) not in _RPF:
        f_ = trx_.dynamics; ncf_ = trx_.nw - nu
        law_ = lambda x_, u_, e_: -trx_.stage_equality(x_, jp.concatenate([u_, jp.zeros(ncf_)]), None, e_)
        def roll_(x0_, U_, e_):
          def step(x_, u_):
            c_ = law_(x_, u_, e_)
            return f_(x_, jp.concatenate([u_, c_])), (x_, c_)
          xN_, (X_, C_) = jax.lax.scan(step, x0_, U_)
          return jp.concatenate([X_, xN_[None]]), C_
        def defect_(X_, W_, e_):
          d_ = jax.vmap(f_)(X_[:-1], W_) - X_[1:]
          h_ = W_[:, nu:] - jax.vmap(law_, (0, 0, None))(X_[:-1], W_[:, :nu], e_)
          return jp.maximum(jp.max(jp.abs(d_)), jp.max(jp.abs(h_)))
        _RPF[id(trx_)] = (jax.jit(roll_), jax.jit(defect_))
      return _RPF[id(trx_)]
    def run_round(U_from, lpec_round):   # one PLF-V solve; round 0 from scratch (or --from-us), LPEC rounds from a step
      sig = sig0; boosts = 0; mu = mu0
      U = toB(jp.zeros((N, nu))) if U_from is None else toB(jp.asarray(U_from))
      X, C = sim(U, sig)
      u_inc = U; r_inc = tg(U); r0 = r_inc; its_ok = None; t_ok = None
      _rh = [(0, 0.0, round(float(r_inc), 5))]; _t_rr = time.perf_counter()   # 2026-11-25: round progress (n_its, s, best r) for offline abort-rule replay
      ip_its = 0; handoff = None; events = []; streams = []; cyc_log = []; jc = 0; r_cyc = None
      ip_free = 0; hf_later = 'incumbent' if handoff_from in ('auto', 'itersim', 'autosim', 'autobest', 'autobestsim') else handoff_from; hf_first = hf_later
      _plan_best = [None]
      n_rx = 0; bx = 0   # re-explorations done; extra LFDDP budget granted by them (v_budget each, as a cycle)
      n_res = 0; _res_pending = [None]   # item 5: residual explorations / dead-end tests done; goal of the next one
      def _resid_check():
        nonlocal n_res
        n_res += 1
        X_inc = np.asarray(_troll(x0C, toC(u_inc), jp.asarray(0.0))[0])
        de_ = _DE.test(task, X_inc)
        gr_ = None if de_['reachable'] else _DE.residual_goal(task, X_inc, de_)
        events.append(('resid-test', it, round(float(de_['frac']), 3), None if gr_ is None else gr_[1], round(r_inc, 4)))
        print('RESID test', events[-1], de_.get('tried'), flush=True)
        _res_pending[0] = gr_
        return gr_ is not None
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
        if mode == 'planbestsim' and _plan_best[0] is not None:   # 2026-11-26: smoothed-law simulation of the plan-best iterate's controls
          Ui_ = toB(jp.asarray(_plan_best[0][3][:, :nu]))
          Xi_, Ci_ = sim(Ui_, sig_)
          if bool(jp.all(jp.isfinite(Xi_))):
            return Xi_, Ui_, Ci_
        if mode == 'planbestsim': mode = 'itersim'
        if mode == 'planbest' and _plan_best[0] is not None:   # 2026-11-26: the exploration's plan-best iterate (gapped, as 'iterate')
          Wi = _plan_best[0][3]
          return toB(jp.asarray(_plan_best[0][2])), toB(jp.asarray(Wi[:, :nu])), toB(jp.asarray(Wi[:, nu:]))
        if mode in ('iterate', 'planbest') and Sip is not None:
          Wi = np.asarray(Sip.cur.w)
          return toB(jp.asarray(np.asarray(Sip.cur.x))), toB(jp.asarray(Wi[:, :nu])), toB(jp.asarray(Wi[:, nu:]))
        if mode == 'itersim' and Sip is not None:   # A-3b: a consistent smoothed-law trajectory of the iterate's controls
          Ui_ = toB(jp.asarray(np.asarray(Sip.cur.w)[:, :nu]))
          Xi_, Ci_ = sim(Ui_, sig_)
          if bool(jp.all(jp.isfinite(Xi_))):
            return Xi_, Ui_, Ci_
        Xr, Cr = restart_point(u_inc, sig_, mode if mode in ('true', 'auto') else 'sim')
        return Xr, u_inc, Cr

      nq_ = task.model.nq
      Qd_l = toB(jp.diag(jp.concatenate([jp.ones(nq_), 0.1 * jp.ones(nx - nq_)]))); R_l = toB(1e-2 * jp.eye(nu)); PN_l = 10.0 * Qd_l
      def cycle_level(jc_):
        LV = [sig_min * 10.0 ** i for i in range(int(round(np.log10(sig0 * 10.0 ** v_up / sig_min))) + 1)]
        s_ref = sgoal(u_inc, sig_min)
        accs = [abs(sgoal(u_inc, l_) - s_ref) / max(r_inc, 1e-12) for l_ in LV]
        if v_level == 'tr':   # trust region in model space: start at sig0, contract x10 per unproductive cycle
          s_ = sig0 * 10.0 ** (v_top - jc_)
          return (s_ if s_ >= sig_min * 0.999 else None), accs
        i_star = max(i_ for i_, a_ in enumerate(accs) if a_ <= kappa or i_ == 0)
        return (LV[i_star + jc_] if i_star + jc_ < len(LV) else None), accs
      def readout_ip(Sip, sig_, P_):
        Wg = toB(Sip.cur.w[:, :nu]); Xg = toB(Sip.cur.x); Cg = toB(Sip.cur.w[:, nu:])
        Ll = S._lin(toL(Xg), toL(Wg), toL(Cg), toL(jp.asarray(S.base * sig_)), toL(P_), toL(jp.zeros((N, nx))), toL(jp.asarray(mu0)))
        K = S._tvlqr(toB(Ll[0]), toB(Ll[1]), Qd_l, R_l, PN_l)
        t0 = time.perf_counter()
        rs, Us_ = true_both(toC(jp.asarray([0.0, 1.0])), QmC, g0C, toC(Xg), toC(Wg), toC(K))
        rs = np.asarray(rs); ib = int(np.argmin(rs)); T['true'] += time.perf_counter() - t0
        return float(rs[ib]), toB(Us_[ib])
      def cycle_start(us, sig_, mode):
        """Start (X, U, C) of a fidelity-cycle excursion at level sig_.  track: TVLQR tracking of the incumbent's TRUE
        trajectory under the smoothed law (an exact smoothed-law trajectory that stays at the incumbent; the mirror of the
        closed-loop read-out); autotrack: the smoothed simulation if it reproduces r* within kappa, else track."""
        us = toB(us)
        if mode == 'lifted':   # the incumbent itself in the lifted variables: true states, controls, TRUE contact forces
          Xt, Ct = truem._rollout(x0C, toC(us), jp.asarray(0.0))
          if bool(jp.all(jp.isfinite(Xt))):
            return toB(Xt), us, toB(Ct[:, :S.ncf])
          mode = 'sim'
        if mode == 'autotrack':
          Xs_, Cs_ = sim(us, sig_)
          if abs(float(plan_goal(QmB, g0B, Xs_)) - r_inc) <= kappa * max(r_inc, 1e-3):
            return Xs_, us, Cs_
          mode = 'track'
        if mode == 'track':
          Xt = toB(truem._rollout(x0C, toC(us), jp.asarray(0.0))[0])
          if bool(jp.all(jp.isfinite(Xt))):
            e_ = toB(jp.asarray(S.base * sig_))
            Ct = S._forces(Xt[:-1], us, e_)
            Ll = S._lin(toL(Xt), toL(us), toL(Ct), toL(e_), toL(p_base), toL(jp.zeros((N, nx))), toL(jp.asarray(mu0)))
            K = S._tvlqr(toB(Ll[0]), toB(Ll[1]), Qd_l, R_l, PN_l)
            Xc, Uc, Cc = S._track(x0B, Xt, us, K, e_)
            if bool(jp.all(jp.isfinite(Xc))):
              return Xc, Uc, Cc
          mode = 'sim'
        Xr_, Cr_ = restart_point(us, sig_, mode)
        return Xr_, us, Cr_
      def explore_local(us, sig_c, sig_f, mu_f, cap, guard_ref):
        """Local fidelity excursion (handoff 4.6 step 1): LFDDP from the incumbent on a MIXED model -- smoothing sig_c and
        the discovery barrier mu0 on the stages where the incumbent's true rollout has no contact force, the fine level
        (sig_f, mu_f) where it has.  Read-outs, ratio test and stall as in the feasible phase; before the true law
        responds only the cap ends it (as the coarse IP excursion).  Updates the incumbent."""
        global SL
        nonlocal r_inc, u_inc, its_ok, t_ok
        t0 = time.perf_counter()
        if SL is None:
          from lfddp_v_perstage import LFDDP as _LV
          SL = _LV(task, lms, vel_w=vel_w, curv=curv, clear_w=opt('--clear-w', None, float), clear_margin=opt('--clear-margin', 0.0))
        Xt_, Ct_ = truem._rollout(x0C, toC(us), jp.asarray(0.0))
        nrm_ = np.asarray(Ct_)[:, :S.ncf] @ np.asarray(S.G).T
        idle = np.all(nrm_ < 1e-6, axis=1)
        if not idle.any():
          return 'busy', 0, 0
        epsv = toB(jp.asarray(S.base * np.where(idle, sig_c, sig_f))); muv = toB(jp.asarray(np.where(idle, mu0, mu_f)))
        P_ = toB(p_base); U_ = toB(us); X_, C_ = SL._roll(x0B, U_, epsv)
        if abs(float(plan_goal(QmB, g0B, X_)) - r_inc) > kappa * max(r_inc, 1e-3):   # 'auto' start, as cycle_start
          Xt_ = toB(Xt_)
          if bool(jp.all(jp.isfinite(Xt_))):
            X_, C_ = Xt_, SL._forces(Xt_[:-1], U_, epsv)
        J_ = float(SL._cost(X_, U_, C_, P_, muv)); reg_ = reg0; lam_ = jp.zeros((N, nx))
        last_resp = 0; lp_ = 0; rp_ = r_inc; k_it = 0; hand = 'cap'; P_rec = R_rec = None; stream = []
        g_ref = r0 if guard_ref is None else guard_ref
        while True:
          k_it += 1
          L_ = SL._lin(toL(X_), toL(U_), toL(C_), toL(epsv), toL(P_), toL(lam_), toL(muv)); L_ = toB(L_)
          fb_, hb_ = L_[8], L_[9]
          G0_ = float(jp.sum(jp.abs(fb_)) + jp.sum(jp.abs(hb_)))
          acc = False
          for _try in range(8):
            k_, K_, d1_, d2_, ok_, lam_n = SL._bwd(L_, U_, toB(jp.asarray(reg_)))
            if not bool(ok_):
              reg_ = max(reg_ * 10, 1e-4); continue
            Xb, Ub, Cb, Jb = SL._fwd_b(X_, U_, C_, k_, K_, fb_, hb_, toB(jp.asarray(ALPHAS)), epsv, x0B, P_, muv, toB(jp.asarray(0.0)))
            Jb = np.asarray(Jb)
            for ia, al in enumerate(ALPHAS):
              ex_ = al * float(d1_) + 0.5 * al * al * float(d2_)
              if G0_ > 1e-9:
                okm = np.isfinite(Jb[ia]) and Jb[ia] + nu_merit * (1 - al) * G0_ < J_ + nu_merit * G0_
              else:
                okm = np.isfinite(Jb[ia]) and Jb[ia] - J_ <= 1e-4 * ex_ and Jb[ia] < J_
              if okm:
                acc = True; break
            if acc:
              break
            reg_ = max(reg_ * 10, 1e-4)
            if reg_ > 1e8:
              break
          if not acc:
            hand = 'converged'; break
          X_, U_, C_, J_ = toB(Xb[ia]), toB(Ub[ia]), toB(Cb[ia]), float(Jb[ia]); lam_ = lam_n
          reg_ = min(max(reg_ * LMF[al], 1e-9), 1e6)
          t1 = time.perf_counter()
          rs, Us_ = true_both(toC(jp.asarray([0.0, 1.0])), QmC, g0C, toC(X_), toC(U_), toC(K_))
          rs = np.asarray(rs); ib = int(np.argmin(rs)); r = float(rs[ib]); T['true'] += time.perf_counter() - t1
          p = float(plan_goal(QmB, g0B, X_))
          mis = False
          if P_rec is None:
            P_rec, R_rec = p, r
          else:
            if P_rec - p > tau * P_rec and r_inc < g_ref and (R_rec - r) < eta * (P_rec - p) and last_resp > 0:
              mis = True
            P_rec, R_rec = min(P_rec, p), min(R_rec, r)
          stream.append((k_it, round(p, 5), round(r, 5)))
          if r < r_inc:
            first_resp = last_resp == 0
            r_inc, u_inc, last_resp = r, toB(Us_[ib]), k_it
            if first_resp or r_inc < (1.0 - tau) * rp_:
              lp_, rp_ = k_it, r_inc
            if its_ok is None and r_inc < 0.01:
              its_ok = ip_its + it + k_it; t_ok = time.perf_counter() - tic
          if r_inc <= stop_tol:
            hand = 'done'; break
          if mis:
            hand = 'mistrust'; break
          if last_resp > 0 and k_it - lp_ >= stall:
            hand = 'stall'; break
          if k_it >= cap:
            hand = 'cap'; break
        T['ip'] += time.perf_counter() - t0
        streams.append(dict(sig=sig_c, r_start=None, stream=stream, hand='local-' + hand, idle=int(idle.sum())))
        return hand, k_it, int(idle.sum())
      def explore(Us, Xs, Cs, sig_, boosts_, cap, stall_=None, guard_ref=None, stall_guard=False, ro_lqr=False, hard_cap=None,
                  hess_=None, guard_first=False, restart_n=0):
        """Lifted IP exploration (PIP loop: IP chunks of 5, true-law read-outs, ratio test, stall) from (Xs, Us, Cs)
        at smoothing sig_ until its first model-change event.  Updates the incumbent."""
        nonlocal r_inc, u_inc, its_ok, t_ok
        t0 = time.perf_counter()
        _hs = [float(v_) for v_ in os.environ.get('HESS_SCHED', '').split(':')] if (guard_first and os.environ.get('HESS_SCHED')) else None
        if _hs is not None:   # 2026-11-26 curvature schedule of the FIRST exploration: HESS_SCHED=h0:K:h1 (weight h0 before IP it K, h1 after)
          hess_ = _hs[0]
        _hs_done = _hs is None
        _bs = [float(v_) for v_ in os.environ['BLUR_SCHED'].split(':')] if (guard_first and os.environ.get('BLUR_SCHED')) else None
        HSx, lmx, trx = (HS_hi, lms_hi, trans_hi) if _bs is not None else (HS, lms, trans)
        PofX = Pex if guard_first else Pof   # workstream A: effort scaling only in discovery explorations
        with _PLOCK:   # the transcription's parameters are shared by concurrent rounds
          trx.params = PofX(boosts_, sig_)
          prm = lmx._params(dict(PHip, smoothing=sig_, **({} if hess_ is None else dict(hess=[hess_, 0, 0]))))
          trx.params = p_base
        prm['hom'] = jp.asarray([sig_, 1.0, 0.0, sig_, S.base])
        Sip = HSx.start(prm, toG(Xs), toG(jp.concatenate([toB(Us), toB(Cs)], 1)), 5, max_iter=max(cap, hard_cap or 0))
        P_rec = None; R_rec = None; last_acc = 0; r_ref = r_inc; lp_ = 0; rp_ = r_inc
        use_prog = prog_stall >= 1 and stall_guard
        stall_ = ip_stall if stall_ is None else stall_
        g_ref = r0 if guard_ref is None else guard_ref
        stream = []; _pb = []   # _pb (2026-11-26, section 15): the first exploration's read-out iterates (it, plan metric p, x, w)
        rpg_ = r_inc; lpg_ = 0; responded = False; it_off = 0; n_rst = 0; rst_log = []   # A-1 / A-5 state
        n_rp = 0; _good = None; _last0 = None; rp_on = guard_first and ip_reproject > 0   # re-projection state
        while True:
          it_ip = it_off + int(Sip.it)
          nxt = None
          if ro_overlap:   # same read-out, but the next IP chunk runs on the GPU while the CPU reads out this iterate
            t1 = time.perf_counter()
            Wg_ = toB(Sip.cur.w[:, :nu]); Xg_ = toB(Sip.cur.x); Cg_ = toB(Sip.cur.w[:, nu:])
            lin_ = lambda: S._lin(toL(Xg_), toL(Wg_), toL(Cg_), toL(jp.asarray(S.base * sig_)), toL(Pof(boosts_, sig_)),
                                  toL(jp.zeros((N, nx))), toL(jp.asarray(mu0)))
            if ro_lqr and DL is GPU:   # GPU work of the read-out goes before the chunk on the stream
              Ll = lin_(); AB_ = (toB(Ll[0]), toB(Ll[1])); jax.block_until_ready(AB_)
            WC_, XC_ = toC(Wg_), toC(Xg_); jax.block_until_ready((WC_, XC_, Cg_))
            p = float(plan_goal(toG(Qm), toG(g0), Sip.cur.x))
            if HS.paused(Sip) and it_ip < max(cap, hard_cap or 0):
              nxt = HSx.resume(prm, Sip, int(Sip.it) + 5)
            T['ro'] += time.perf_counter() - t1
            t1 = time.perf_counter()
            if ro_lqr:
              if DL is not GPU:
                Ll = lin_(); AB_ = (toB(Ll[0]), toB(Ll[1]))
              K = S._tvlqr(*AB_, Qd_l, R_l, PN_l)
              rs, Us_ = true_both(toC(jp.asarray([0.0, 1.0])), QmC, g0C, XC_, WC_, toC(K))
              rs = np.asarray(rs); ib = int(np.argmin(rs)); r, Wg = float(rs[ib]), toB(Us_[ib])
            else:
              r = float(true_eval(QmC, g0C, x0C, WC_)); Wg = Wg_
            T['true'] += time.perf_counter() - t1
          else:
            if ro_lqr:
              r, Wg = readout_ip(Sip, sig_, Pof(boosts_, sig_))
            else:
              Wg = Sip.cur.w[:, :nu]; r = tg(Wg)
            p = float(plan_goal(toG(Qm), toG(g0), Sip.cur.x))
          mis = False
          if P_rec is None:
            P_rec, R_rec = p, r
          else:
            if P_rec - p > tau * P_rec and r_inc < g_ref and (R_rec - r) < eta * (P_rec - p):
              mis = True
            P_rec, R_rec = min(P_rec, p), min(R_rec, r)
          stream.append((it_ip, round(p, 5), round(r, 5)))
          # 2026-11-28 r3 PB_CLEAN=1: keep restoration-mode iterates (the ones that trigger --ip-reproject; their state iterate can
          # carry the object to the goal through dynamics defects, p 0.6 vs 5.3 with a 0.1 mm rollout) out of the plan-best pool
          _pb_bad = os.environ.get('PB_CLEAN') == '1' and int(Sip.mode) == 1
          if guard_first and (handoff_from in ('autobest', 'autobestsim') or (_bs is not None and len(_bs) > 2) or (reexplore and reexplore_mode == 'c')) and np.isfinite(p) and not _pb_bad:
            _pb.append((it_ip, p, np.asarray(Sip.cur.x), np.asarray(Sip.cur.w)))
          _dump('ip', it=it_ip, sig=sig_, p=p, r=r, X=Sip.cur.x, W=Sip.cur.w, Uro=Wg, status=Sip.status,
                **(dict(tr=Sip.trace[:int(Sip.trace_n)]) if os.environ.get('IP_TRACE') == '1' else {}))
          if r < r_inc:
            first_resp = last_acc == 0
            r_inc, u_inc, last_acc = r, toB(Wg), it_ip
            if first_resp or r_inc < (1.0 - tau) * rp_:   # the progress window starts at the true law's first response
              lp_, rp_ = it_ip, r_inc
            if r_inc < (1.0 - (ip_guard_tau if (guard_first and ip_guard_tau > 0) else tau)) * rpg_:   # A-1: a meaningful (tau-relative) response of the true law
              lpg_, rpg_, responded = it_ip, r_inc, True
            if its_ok is None and r_inc < 0.01:
              its_ok = it_ip; t_ok = time.perf_counter() - tic
          if r_inc <= stop_tol:
            hand = 'done'; break
          if guard_first:   # A-1: before a meaningful response only the cap (or the IP itself) ends the first exploration
            mis = mis and responded
            stalled = responded and it_ip - lpg_ >= stall_
          else:
            # stall_guard: before the true law has responded in this excursion (no new incumbent yet) only the cap ends it
            stalled = it_ip - (lp_ if use_prog else last_acc) >= stall_ and not (stall_guard and last_acc == 0)
          # hard_cap: the discovery cap only binds before the true law has responded; afterwards stall/mistrust end the
          # excursion (a budget stop is not a stall), bounded by hard_cap (the run's remaining budget)
          capped = it_ip >= cap if (hard_cap is None or last_acc == 0) else it_ip >= hard_cap
          if rp_on and not (mis or stalled or capped):
            e_rp = toB(jp.asarray(S.base * sig_)); roll_x, defect_x = _rp_fns(trx)
            bad_ = int(Sip.mode) == 1 or not HS.paused(Sip)
            if not bad_:
              _last0 = (it_ip, np.asarray(Sip.cur.x), np.asarray(Sip.cur.w))
              if float(defect_x(toB(Sip.cur.x), toB(Sip.cur.w), e_rp)) < reproj_tol:
                _good = _last0
            elif n_rp < ip_reproject and it_ip < cap - 10:
              src_ = _good or _last0
              U_rp = toB(jp.zeros((N, nu))) if src_ is None else toB(jp.asarray(src_[2][:, :nu]))
              X_rp, C_rp = roll_x(x0B, U_rp, e_rp)
              if bool(jp.all(jp.isfinite(X_rp))):
                rst_log.append(('reproj', it_ip, int(Sip.status), int(Sip.mode), None if src_ is None else src_[0], _good is not None))
                n_rp += 1; it_off = it_ip; _good = None; _last0 = None
                Sip = HSx.start(prm, toG(X_rp), toG(jp.concatenate([U_rp, C_rp], 1)), 5, max_iter=max(cap, hard_cap or 0) - it_ip)
                if os.environ.get('STAGE2_FIX') == '1' and int(Sip.status) == 6:   # r3: same STEP_ERROR at a contact-rich start -> contact vars 0
                  Sip = HSx.start(prm, toG(X_rp), toG(jp.concatenate([U_rp, jp.zeros_like(C_rp)], 1)), 5, max_iter=max(cap, hard_cap or 0) - it_ip)
                  rst_log.append(('rpfix', it_ip, int(Sip.status)))
                continue
          if not (mis or stalled or capped) and not HS.paused(Sip) and n_rst < restart_n and not responded and it_ip < cap - 5:
            # A-5: the IP stopped on its own before the cap without a response: restart from its iterate (fresh filter, barrier)
            rst_log.append((it_ip, int(Sip.status))); n_rst += 1; it_off = it_ip
            Sip = HSx.start(prm, toG(Sip.cur.x), toG(Sip.cur.w), 5, max_iter=cap - it_ip)
            continue
          # 2026-11-27 STAGE1_PTAU=t: also leave the first stage as soon as the PLAN has responded (plan metric below (1 - t) x its
          # first read-out): the stage-1 model has then found an opposed grasp, and what it does next (a last-moment hover lift of
          # the light planning cube) is not something the true law reproduces
          _ptau = float(os.environ.get('STAGE1_PTAU', '0') or 0)
          _pfirst = stream[0][1] if stream else p
          _presp = _ptau > 0 and np.isfinite(p) and p < (1.0 - _ptau) * _pfirst and HS.paused(Sip) and int(Sip.mode) == 0
          _in_mid = _bs is not None and HS_mid is not None and any(HSx is m_[0] for m_ in _MID)
          if _bs is not None and len(_bs) > 2 and HSx is not HS and not (mis or stalled) and ((it_ip >= _bs[1] and not _in_mid) or capped or not HS.paused(Sip) or _presp):
            # 2026-11-26 (section 15) two-stage exploration, BLUR_SCHED=W:K:N2: at iteration K, or when the IP on the blurred model
            # stops on its own, restart the IP on the run's model from the PLAN-BEST read-out iterate (the last iterate if none is
            # stored) and give it N2 more iterations.
            _q = None
            if _pb and os.environ.get('STAGE2_SRC') != 'last':   # r3 STAGE2_SRC=last: stage 2 from the LAST stage-1 iterate (an
              # immovable-object stage-1 model makes plan-best meaningless: a straddle does not lower p there)
              pm_ = min(q_[1] for q_ in _pb); _q = [q_ for q_ in _pb if q_[1] <= 1.005 * pm_][-1]
            x_s, w_s =(toG(jp.asarray(_q[2])), toG(jp.asarray(_q[3]))) if _q is not None else (toG(Sip.cur.x), toG(Sip.cur.w))
            rst_log.append(('stage2', it_ip, int(Sip.status), None if _q is None else _q[0], bool(_presp)))
            if os.environ.get('STAGE2_SIM') == '1':   # 2026-11-27: stage 2 starts from the ROLLOUT of the source iterate's controls under
              # the stage-2 model (a consistent trajectory of that model); needed when the stage-1 model differs in more than the
              # contact normals (PLAN_MODEL with PLAN_STAGE=2: a stage-1 plan is not a trajectory of the true-mass model)
              U_2 = toB(jp.asarray(np.asarray(w_s)[:, :nu])); X_2, C_2 = _rp_fns(trans)[0](x0B, U_2, toB(jp.asarray(S.base * sig_)))
              if bool(jp.all(jp.isfinite(X_2))):
                x_s, w_s = toG(X_2), toG(jp.concatenate([U_2, C_2], 1)); rst_log.append(('stage2sim', it_ip))
            if _q is not None: _plan_best[0] = _q   # fallback hand-off if the second stage yields no read-out
            _nxt = None
            if HS_mid is not None:   # next ramp stage: stage 1 -> middle 0 -> middle 1 -> ... -> the run's model
              if HSx is HS_hi:
                _nxt = 0
              else:
                _cur = [i_ for i_, m_ in enumerate(_MID) if HSx is m_[0]]
                _nxt = _cur[0] + 1 if _cur and _cur[0] + 1 < len(_MID) else None
            if _nxt is not None:   # 2026-11-27 (nx) mass ramp: stage 1 -> middle model for RAMP_N its
              _hsm, _lmm, _trm, _rn_i = _MID[_nxt]
              U_m = toB(jp.asarray(np.asarray(w_s)[:, :nu]))
              if os.environ.get('STAGE2_SIM') == '1':   # the stage-2 rollout above was under the run's model: redo it under the middle model
                U_m = toB(jp.asarray(np.asarray(_q[3] if _q is not None else Sip.cur.w)[:, :nu]))
              X_m, C_m = _rp_fns(_trm)[0](x0B, U_m, toB(jp.asarray(S.base * sig_)))
              if bool(jp.all(jp.isfinite(X_m))):
                x_s, w_s = toG(X_m), toG(jp.concatenate([U_m, C_m], 1)); rst_log.append(('ramp', it_ip))
              HSx, lmx, trx = _hsm, _lmm, _trm
              with _PLOCK:
                trx.params = PofX(boosts_, sig_)
                prm = lmx._params(dict(PHip, smoothing=sig_, **({} if hess_ is None else dict(hess=[hess_, 0, 0]))))
                trx.params = p_base
              prm['hom'] = jp.asarray([sig_, 1.0, 0.0, sig_, S.base])
              _rn = _rn_i
              it_off = it_ip; cap = it_ip + _rn; _pb = []; _good = None; _last0 = ((it_ip, np.asarray(x_s), np.asarray(w_s)) if os.environ.get('STAGE2_FIX') == '1' else None)  # r3: a reproj right after the switch restarts from the stage start, not zero controls
              Sip = HSx.start(prm, x_s, w_s, 5, max_iter=_rn)
              continue
            HSx, lmx, trx = HS, lms, trans
            with _PLOCK:
              trans.params = PofX(boosts_, sig_)
              prm = lms._params(dict(PHip, smoothing=sig_, **({} if hess_ is None else dict(hess=[hess_, 0, 0]))))
              trans.params = p_base
            prm['hom'] = jp.asarray([sig_, 1.0, 0.0, sig_, S.base])
            it_off = it_ip; cap = it_ip + int(_bs[2]); _pb = []; _good = None; _last0 = ((it_ip, np.asarray(x_s), np.asarray(w_s)) if os.environ.get('STAGE2_FIX') == '1' else None)  # r3: a reproj right after the switch restarts from the stage start, not zero controls
            Sip = HS.start(prm, x_s, w_s, 5, max_iter=int(_bs[2]))
            if os.environ.get('STAGE2_FIX') == '1' and int(Sip.status) == 6:
              # 2026-11-28 r3: the stage-2 IP dies with STEP_ERROR on its first iteration when it starts from a contact-rich
              # iterate (KHCK 4/4, CS_KSS5P s5); the reproj fallback then restarts from ZERO controls.  Diagnose + try other starts.
              _xs, _ws = np.asarray(x_s), np.asarray(w_s)
              print('STAGE2_FIX diag', json.dumps(dict(it=it_ip, x_finite=bool(np.isfinite(_xs).all()), w_finite=bool(np.isfinite(_ws).all()),
                    u_absmax=float(np.abs(_ws[:, :nu]).max()), c_absmax=float(np.abs(_ws[:, nu:]).max()), c_min=float(_ws[:, nu:].min()),
                    st_it=int(Sip.it), mode=int(Sip.mode))), flush=True)
              _alts = [('zeroC', x_s, toG(jp.concatenate([jp.asarray(_ws[:, :nu]), jp.zeros_like(jp.asarray(_ws[:, nu:]))], 1)))]
              if _q is not None:
                _alts.append(('src', toG(jp.asarray(_q[2])), toG(jp.asarray(_q[3]))))
              _U0 = toB(jp.zeros((N, nu))); _X0, _C0 = _rp_fns(trans)[0](x0B, _U0, toB(jp.asarray(S.base * sig_)))
              _alts.append(('zeroU', toG(_X0), toG(jp.concatenate([_U0, _C0], 1))))
              for _nm, _xa, _wa in _alts:
                _S2 = HS.start(prm, _xa, _wa, 5, max_iter=int(_bs[2]))
                rst_log.append(('s2fix', _nm, int(_S2.status), int(_S2.it)))
                print('STAGE2_FIX try', _nm, 'status', int(_S2.status), 'it', int(_S2.it), flush=True)
                if int(_S2.status) != 6:
                  Sip = _S2; break
            continue
          if mis or stalled or capped or not HS.paused(Sip):
            hand = 'mistrust' if mis else ('stall' if stalled else 'cap'); break
          if not _hs_done and it_ip >= _hs[1]:   # HESS_SCHED switch: new curvature weight, relinearize + reset the filter
            _hs_done = True
            with _PLOCK:
              trx.params = PofX(boosts_, sig_)
              prm = lmx._params(dict(PHip, smoothing=sig_, hess=[_hs[2], 0, 0]))
              trx.params = p_base
            hess_ = _hs[2]
            prm['hom'] = jp.asarray([sig_, 1.0, 0.0, sig_, S.base])
            Sip = HSx.resume(prm, Sip, int(Sip.it) + 5, relin=True)
            continue
          if _bs is not None and HSx is not HS and it_ip >= _bs[1] and not _in_mid:   # BLUR_SCHED switch: restart the IP on the run's model
            HSx, lmx, trx = HS, lms, trans
            with _PLOCK:
              trans.params = PofX(boosts_, sig_)
              prm = lms._params(dict(PHip, smoothing=sig_, **({} if hess_ is None else dict(hess=[hess_, 0, 0]))))
              trans.params = p_base
            prm['hom'] = jp.asarray([sig_, 1.0, 0.0, sig_, S.base])
            it_off = it_ip
            Sip = HS.start(prm, toG(Sip.cur.x), toG(Sip.cur.w), 5, max_iter=max(cap, hard_cap or 0) - it_ip)
            continue
          Sip = nxt if nxt is not None else HSx.resume(prm, Sip, int(Sip.it) + 5)
        T['ip'] += time.perf_counter() - t0
        if _pb:   # plan-best iterate: the LATEST read-out iterate whose plan metric is within 0.5% of the lowest one
          pm_ = min(q_[1] for q_ in _pb); _plan_best[0] = [q_ for q_ in _pb if q_[1] <= 1.005 * pm_][-1]
        streams.append(dict(sig=sig_, r_start=r_ref, stream=stream, hand=hand, status=int(Sip.status), paused=bool(HS.paused(Sip)),
                            plan_best=(None if not _pb else (_plan_best[0][0], round(_plan_best[0][1], 5))),
                            responded=responded, restarts=rst_log))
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
      elif warm == 'pip' and U_from is not None and lpec_start == 'fine' and lpec_round:
        # LPEC round, fine start: the step is a step on the true law's linearization with a chosen contact branch;
        # continue with the feasible phase at the finest level (the ladder's end state: sig_min, barrier cut at every
        # sharpening, no boost) instead of re-running discovery from a coarse level.  Cycles remain available.
        sig = sig_min; mu = mu0 * mu_fac ** int(round(np.log10(sig0 / sig_min))); boosts = 0
        handoff = 'lpec-fine'; ip_its = 0; Sip = None
        events.append(('lpec-fine', round(r_inc, 4)))
        X, U, C = cycle_start(U, sig, 'auto')
      elif warm == 'pip':
        if U_from is not None:   # the first exploration is a coarse excursion from an incumbent: cycle settings
          s_first = cycle_level(0)[0] if v_level in ('acc', 'tr') else sig0
          events.append(('from-us', round(r_inc, 4), s_first, cycle_level(0)[1]))
          X, U_s, C = cycle_start(U, s_first, v_restart or restart)
          Sip, handoff, ip_its = explore(U_s, X, C, s_first, 0, v_cap if v_cap > 0 else warm_ip, v_stall if v_stall > 0 else None,
                                         None, v_guard >= 2, ip_ro == 'lqr', (total_budget - 10) if v_guard >= 3 else None,
                                         ip_hess_cyc)
          sig = s_first
        else:
          Sip, handoff, ip_its = explore(U, X, C, sig0, 0, ip_cap_first if ip_cap_first > 0 else warm_ip,
                                         ro_lqr=(ip_ro == 'lqr' and ip_ro_scope == 'all'), guard_first=bool(ip_guard),
                                         restart_n=2 if ip_restart else 0)
          if ip_cap_first > 0:   # A-4: the first exploration's iterations beyond --warm-ip are free of --total-budget
            ip_free = max(0, ip_its - warm_ip)
          if handoff_from in ('auto', 'autosim', 'autobest', 'autobestsim'):
            hf_first = 'incumbent' if streams[-1]['responded'] else {'auto': 'iterate', 'autosim': 'itersim', 'autobest': 'planbest', 'autobestsim': 'planbestsim'}[handoff_from]
            if hf_first in ('planbest', 'planbestsim') and _plan_best[0] is not None:
              _dump('pb', it=_plan_best[0][0], p=_plan_best[0][1], X=_plan_best[0][2], W=_plan_best[0][3])
          elif handoff_from == 'itersim':
            hf_first = 'itersim'
        # PIP's model-management decision at the hand-off
        if handoff != 'done':
          if sig_ddp > 0:
            sig = sig_ddp
          elif sig > sig_min * 1.0001 and abs(sgoal(u_inc, sig) - sgoal(u_inc, sig_min)) > kappa * r_inc:
            sig = sig * 0.1; mu = mu * (mu_fac if handoff_mucut else 1.0)
          else:
            boosts = 1
          events.append(('handoff-' + handoff, ip_its, sig, boosts))
        if hf_first != hf_later:
          events.append(('handoff-from', hf_first))
        X, U, C = start_point(Sip, sig, hf_first)
      P = Pof(boosts, sig)
      # ---------------- phase B: LFDDP ----------------
      lam = jp.zeros((N, nx))
      reg = reg0; it = 0; last_acc = 0; trace = []; reason = 'budget'; n_acc = 0
      _lps = [0]
      _lp_hist = []
      last_prog = 0; r_prog = r_inc
      P_rec = None; R_rec = None; alpha = None; last_change = 0; n_cycle = 0; n_v = 0
      J = float(S._cost(X, U, C, toB(P), toB(jp.asarray(mu))))
      _dump('ddp0', it=0, sig=sig, mu=mu, boosts=boosts, J=J, r=r_inc, X=X, U=U, C=C, Uinc=u_inc)
      if os.environ.get('STOP_FIRST') == '1':   # 2026-11-26: census-only run: stop after the first exploration's hand-off (one seed per process)
        print('STOPFIRST ' + json.dumps(dict(task=name, label=label, seed=seed, r_inc=r_inc, ip_its=ip_its, handoff=handoff, hf=hf_first,
                                               stream=streams[-1] if streams else None), default=str), flush=True)
        if os.environ.get('STOP_FIRST_MULTI') == '1': raise _StopFirst()   # 2026-11-26 (section 15): census of several seeds with one compile
        sys.exit(0)
      while it < budget + bx + v_budget * n_v and handoff != 'done' and r_inc > stop_tol and ip_its - ip_free + it < total_budget + bx + v_budget * n_v \
          and not (_rob and its_ok is not None and ip_its + it - its_ok > _rob_extra):
        if _ITER_CAP > 0 and ip_its + it >= _ITER_CAP:   # 2026-11-30 ITER_CAP: debug-lane early stop (calibrated on its-to-solve)
          reason = 'itercap'; events.append(('itercap', ip_its + it)); break
        # 2026-11-24 LPEC screening (env LPEC_PROBE > 0): an LPEC round's re-solve is a probe of LPEC_PROBE iterations
        # (IP + LFDDP); it continues only if it has already beaten the pre-round best by the acceptance margin tau.
        # (Screening the raw step's true goal instead would have dropped 64 of 65 accepted rounds: the re-solve does the work.)
        if lpec_round and (not _rh or _rh[-1][2] != round(float(r_inc), 5) or (ip_its + it) - _rh[-1][0] >= 25):
          _rh.append((ip_its + it, round(time.perf_counter() - _t_rr, 1), round(float(r_inc), 5)))
        if lpec_round and _lp_probe > 0:
          _n = ip_its + it; _lp_hist.append((_n, r_inc))
          if _n >= _lp_probe and r_inc >= (1.0 - tau) * best['r']:
            if _lp_mode == 'rate':   # 2026-11-25: abort only a round that is FLAT over the last _lp_win iterations
              _old = [r_ for n_, r_ in _lp_hist if n_ <= _n - _lp_win]
              flat = bool(_old) and (_old[-1] - r_inc) < tau * _old[-1]
            else:
              flat = True
            if flat:
              reason = 'lpec-screened'; events.append(('lpec-screened', _n, round(r_inc, 4), round(best['r'], 4))); break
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
        if ls_spec and ls_mode == 'par':
          # speculative attempts (same result as the sequential loop below): a rejected attempt is always followed by
          # one at reg' = max(10 reg, 1e-4), so that backward pass is computed up front and both line searches run at
          # once (CPU devices 0-4 and 5-9); they are evaluated in the sequential order.
          def _ls(bw, off):
            k_, K_ = bw[0], bw[1]
            return [S._fwd(*[jax.device_put(t_, CPUS[off + ia]) for t_ in (X, U, C, k_, K_, fbar, hbar)],
                           jax.device_put(jp.asarray(al), CPUS[off + ia]),
                           *[jax.device_put(t_, CPUS[off + ia]) for t_ in (epsB, x0B, PB, muB, ksB)])
                    for ia, al in enumerate(ALPHAS)]
          def _bw(rg_):
            t0 = time.perf_counter()
            o = S._bwd(L, U, toB(jp.asarray(rg_))); T['n_bwd'] += 1
            o = (o[0], o[1], float(o[2]), float(o[3]), bool(o[4]), o[5]); T['bwd'] += time.perf_counter() - t0
            return o
          def _accept(outs, bw):
            for ia, al in enumerate(ALPHAS):
              Jn_ = float(outs[ia][3]); ex_ = al * bw[2] + 0.5 * al * al * bw[3]
              if G0 > 1e-9:
                okm_ = np.isfinite(Jn_) and Jn_ + nu_merit * (1 - al) * G0 < J + nu_merit * G0
              else:
                okm_ = np.isfinite(Jn_) and Jn_ - J <= 1e-4 * ex_ and Jn_ < J
              if okm_:
                return ia, al, Jn_
            return None
          n_try = 0; pend = None
          while n_try < 8:
            bwA = pend if pend is not None else _bw(reg)
            pend = None
            if not bwA[4]:
              reg = max(reg * 10, 1e-4); n_try += 1; continue
            if G0 <= 1e-9 and abs(bwA[2]) < tol_d * max(Jtask, 1e-3):
              conv = True; break
            reg_n = max(reg * 10, 1e-4)
            bwB = _bw(reg_n) if (n_try + 1 < 8 and reg_n <= 1e8) else None   # before the line searches occupy the CPUs
            t0 = time.perf_counter()
            outA = _ls(bwA, 0); T['n_ls'] += 1
            outB = _ls(bwB, 5) if (bwB is not None and bwB[4] and not (G0 <= 1e-9 and abs(bwB[2]) < tol_d * max(Jtask, 1e-3))) else None
            resA = _accept(outA, bwA)
            if resA is not None:
              ia, alpha, Jn = resA; k, K, d1, d2, ok, lam_n = bwA
              Xn, Un, Cn = toB(outA[ia][0]), toB(outA[ia][1]), toB(outA[ia][2]); accepted = True
              T['fwd'] += time.perf_counter() - t0; break
            T['fwd'] += time.perf_counter() - t0
            reg = reg_n; n_try += 1
            if reg > 1e8 or bwB is None:
              break
            if outB is None:      # attempt B: Cholesky failure or converged -> as the sequential loop
              pend = bwB; continue
            T['n_ls'] += 1; t0 = time.perf_counter()
            resB = _accept(outB, bwB)
            T['fwd'] += time.perf_counter() - t0
            if resB is not None:
              ia, alpha, Jn = resB; k, K, d1, d2, ok, lam_n = bwB
              Xn, Un, Cn = toB(outB[ia][0]), toB(outB[ia][1]), toB(outB[ia][2]); accepted = True; break
            reg = max(reg * 10, 1e-4); n_try += 1
            if reg > 1e8:
              break
        else:
          for _try in range(8):
            t0 = time.perf_counter()
            k, K, d1, d2, ok, lam_n = S._bwd(L, U, toB(jp.asarray(reg)))
            T['n_bwd'] += 1
            d1, d2, ok = float(d1), float(d2), bool(ok)
            T['bwd'] += time.perf_counter() - t0
            if not ok:
              reg = max(reg * 10, 1e-4); continue
            if verbose:
              print(f'  it {it} try {_try} reg {reg:.1e} d1 {d1:.3e} J {J:.4f} G0 {G0:.2e}', flush=True)
            if G0 <= 1e-9 and abs(d1) < tol_d * max(Jtask, 1e-3):
              conv = True; break
            t0 = time.perf_counter()
            T['n_ls'] += 1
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
              if verbose >= 2:
                print(f'    ls a {al:.3g}: predicted {exp:.3e} actual {Jn - J:.3e} ratio {(Jn - J) / exp if exp else float("nan"):.3e}', flush=True)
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
          _dump('ddp', it=it, sig=sig, mu=mu, boosts=boosts, J=J, alpha=alpha, reg=reg, d1=d1, d2=d2, X=X, U=U, C=C, k=k, G0=G0)
          if _DUMP_MAX and it >= _DUMP_MAX: print('DUMP_MAX reached', flush=True); os._exit(0)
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
              if r_inc < (1.0 - tau) * r_prog:
                last_prog, r_prog = it, r_inc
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
            _dump('ro', it=it, r=r, r_inc=r_inc, cand=cand)
            print('TRACE', trace[-1], flush=True)
        else:
          conv = True
        if r_inc <= stop_tol:
          reason = 'done'; break
        prog_on = prog_stall == 2 or (prog_stall == 1 and n_v > 0)
        # the feasible phase's budget ends short of the goal: as exhausted as a finished ladder -> fidelity cycle
        force_cycle = (vcyc and v_bud_cycle and n_v < vcyc and warm == 'pip' and r_inc >= 0.01 and it >= budget + bx + v_budget * n_v
                       and ip_its - ip_free + it < total_budget + bx + v_budget * (n_v + 1))
        if conv or mis or force_cycle or it - (last_prog if prog_on else last_acc) >= stall:
          why = 'mistrust' if mis else ('converged' if conv else 'stall')
          inacc = sig > sig_min * 1.0001 and abs(sgoal(u_inc, sig) - sgoal(u_inc, sig_min)) > kappa * r_inc
          if not force_cycle and sig > sig_min * 1.0001 and (inacc or boosts >= max_boosts):
            sig = max(sig_min, sig * 0.1); mu = mu * mu_fac; events.append((why + '-sharpen', it, sig))
          elif boosts < max_boosts and not force_cycle:
            boosts += 1; P = Pof(boosts, sig); events.append((why + '-boost', it, boosts))
          elif (reexplore and n_rx < reexplore and not lpec_round and U_from is None and warm == 'pip' and r_inc >= 0.01
                and r_inc > (1.0 - (ip_guard_tau if ip_guard_tau > 0 else tau)) * r0):
            # 2026-11-26 workstream X: round 0 has not responded meaningfully -> explore again with the first-exploration rules
            n_rx += 1
            U_rx = None
            if reexplore_mode == 'c' and _plan_best[0] is not None:   # X-c: continue the drift from the plan-best controls
              U_rx = toB(jp.asarray(_plan_best[0][3][:, :nu]))
            if U_rx is None:   # X-a / X-b (or no plan-best stored): all-zero controls, as round 0
              U_rx = toB(jp.zeros((N, nu)))
            X_rx, C_rx = sim(U_rx, sig0)
            if not bool(jp.all(jp.isfinite(X_rx))):
              U_rx = toB(jp.zeros((N, nu))); X_rx, C_rx = sim(U_rx, sig0)
            h_rx = None
            if reexplore_mode == 'a' and n_rx % 2 == 1:   # the other curvature weight (1 <-> 0.5); even re-explorations: round 0's
              h_rx = 0.5 if abs(ip_hess - 1.0) < 1e-9 else 1.0
            _plan_best[0] = None   # the re-exploration's own plan-best iterate
            Sip, hand, its_c = explore(U_rx, X_rx, C_rx, sig0, 0, ip_cap_first if ip_cap_first > 0 else warm_ip,
                                       ro_lqr=(ip_ro == 'lqr' and ip_ro_scope == 'all'), guard_first=bool(ip_guard),
                                       restart_n=2 if ip_restart else 0, hess_=h_rx)
            ip_its += its_c; ip_free += its_c; bx += v_budget   # IP its free (as A-4); its LFDDP gets a cycle's budget
            streams[-1]['reexplore'] = (n_rx, reexplore_mode, h_rx)
            events.append(('reexplore-' + hand, it, its_c, n_rx, reexplore_mode, h_rx, round(r_inc, 4)))
            if hand == 'done' or r_inc <= stop_tol:
              reason = 'done'; break
            if handoff_from in ('auto', 'autosim', 'autobest', 'autobestsim'):
              hf_rx = 'incumbent' if streams[-1]['responded'] else {'auto': 'iterate', 'autosim': 'itersim', 'autobest': 'planbest', 'autobestsim': 'planbestsim'}[handoff_from]
            else:
              hf_rx = hf_first
            sig, mu, boosts = sig0, mu0, 0   # fresh model ladder, PIP's hand-off decision as after the first exploration
            if sig > sig_min * 1.0001 and abs(sgoal(u_inc, sig) - sgoal(u_inc, sig_min)) > kappa * r_inc:
              sig = sig * 0.1; mu = mu * (mu_fac if handoff_mucut else 1.0)
            else:
              boosts = 1
            events.append(('rx-handoff', hf_rx, sig, boosts))
            X, U, C = start_point(Sip, sig, hf_rx)
            P = Pof(boosts, sig); J = float(S._cost(X, U, C, toB(P), toB(jp.asarray(mu)))); reg = reg0
            last_acc = it; lam = jp.zeros((N, nx)); P_rec = None; last_change = it; last_prog, r_prog = it, r_inc
            continue
          elif (resid_ex and n_res < resid_ex and not lpec_round and U_from is None and warm == 'pip' and r_inc >= 0.01
                and _resid_check()):
            gr_, cname_ = _res_pending[0]
            _resgoal[0] = jp.asarray(gr_)
            X_rs, C_rs = sim(u_inc, sig0)
            U_rs = u_inc
            if not bool(jp.all(jp.isfinite(X_rs))):
              U_rs = toB(jp.zeros((N, nu))); X_rs, C_rs = sim(U_rs, sig0)
            _plan_best[0] = None
            try:
              Sip, hand, its_c = explore(U_rs, X_rs, C_rs, sig0, 0, ip_cap_first if ip_cap_first > 0 else warm_ip,
                                         ro_lqr=(ip_ro == 'lqr' and ip_ro_scope == 'all'), guard_first=bool(ip_guard),
                                         restart_n=2 if ip_restart else 0)
            finally:
              _resgoal[0] = None
            ip_its += its_c; ip_free += its_c; bx += v_budget   # as a re-exploration: IP its free, a cycle's LFDDP budget
            streams[-1]['resid'] = cname_
            events.append(('resid-' + hand, it, its_c, cname_, round(r_inc, 4)))
            print('RESID explored', events[-1], flush=True)
            if hand == 'done' or r_inc <= stop_tol:
              reason = 'done'; break
            if handoff_from in ('auto', 'autosim', 'autobest', 'autobestsim'):
              hf_rs = 'incumbent' if streams[-1]['responded'] else {'auto': 'iterate', 'autosim': 'itersim', 'autobest': 'planbest', 'autobestsim': 'planbestsim'}[handoff_from]
            else:
              hf_rs = hf_first
            sig, mu, boosts = sig0, mu0, 0
            if sig > sig_min * 1.0001 and abs(sgoal(u_inc, sig) - sgoal(u_inc, sig_min)) > kappa * r_inc:
              sig = sig * 0.1; mu = mu * (mu_fac if handoff_mucut else 1.0)
            else:
              boosts = 1
            events.append(('rs-handoff', hf_rs, sig, boosts))
            X, U, C = start_point(Sip, sig, hf_rs)
            P = Pof(boosts, sig); J = float(S._cost(X, U, C, toB(P), toB(jp.asarray(mu)))); reg = reg0
            last_acc = it; lam = jp.zeros((N, nx)); P_rec = None; last_change = it; last_prog, r_prog = it, r_inc
            continue
          elif (reexplore_exit and reexplore and n_rx >= reexplore and not lpec_round and U_from is None and r_inc >= 0.01
                and r_inc > (1.0 - (ip_guard_tau if ip_guard_tau > 0 else tau)) * r0):
            reason = 'rx-exit'; break   # FX-4: no response after N re-explorations -> no Gauss-Newton cycles, no LPEC
          elif not force_cycle and cycle and n_cycle < cycle and warm == 'pip' and ip_its - ip_free + it < total_budget + bx:
            # the feasible phase is stuck at a local minimum short of the goal: re-explore with the lifted IP
            n_cycle += 1
            Xr, Cr = restart_point(u_inc, sig, restart)
            Sip, hand, its_c = explore(u_inc, Xr, Cr, sig, boosts, ip_cycle, ro_lqr=(ip_ro == 'lqr' and ip_ro_scope == 'all'))
            ip_its += its_c; events.append(('cycle-' + hand, it, its_c))
            if hand == 'done':
              reason = 'done'; break
            X, U, C = start_point(Sip, sig, hf_later)
            P = Pof(boosts, sig); J = float(S._cost(X, U, C, toB(P), toB(jp.asarray(mu)))); reg = reg0
            last_acc = it; lam = jp.zeros((N, nx)); P_rec = None; last_change = it; last_prog, r_prog = it, r_inc
            continue
          elif (_lp_stall_max > 0 and _lps[0] < _lp_stall_max and not force_cycle and r_inc >= 0.01
                and sig <= sig_min * 1.0001 and ip_its - ip_free + it < total_budget + bx + v_budget * (n_v + 1)):
            # 2026-11-25 E-L3: LPEC step at an intermediate stall (finest level exhausted, before the coarse fidelity
            # cycle); LFDDP restarts from the step.  The incumbent only moves on a better true read-out (safe).
            _lps[0] += 1
            stp_ = _inner_lp(np.asarray(u_inc), lpec_d0)
            events.append(('lpec-stall', it, stp_.get('nbi'), stp_.get('released'),
                           None if stp_.get('U1') is None else round(float(stp_['goal_true']), 4)))
            if stp_.get('U1') is not None:
              U = toB(jp.asarray(stp_['U1'])); X, C = restart_point(U, sig, 'sim')
              P = Pof(boosts, sig); J = float(S._cost(X, U, C, toB(P), toB(jp.asarray(mu)))); reg = reg0
              last_acc = it; lam = jp.zeros((N, nx)); P_rec = None; last_change = it; last_prog, r_prog = it, r_inc
              continue
          elif vcyc and n_v < vcyc and warm == 'pip' and r_inc >= 0.01 and ip_its - ip_free + it < total_budget + bx + v_budget * (n_v + 1):
            # fidelity cycle: the fine model is exhausted short of the goal -> re-explore from the incumbent at a coarse
            # level with the discovery barrier; coarsen further (x10) after a cycle without sufficient decrease
            if r_cyc is not None:
              jc = 0 if r_inc < (1.0 - tau) * r_cyc else jc + 1
            sig_c, accs = cycle_level(jc)
            if v_level in ('acc', 'tr'):
              if sig_c is None:
                reason = 'exhausted'; break
            else:
              if jc > v_up:
                reason = 'exhausted'; break
              sig_c = sig0 * 10.0 ** jc
            n_v += 1; r_cyc = r_inc
            if v_local:   # coarse only on the incumbent's idle stages (LFDDP on the mixed model)
              hand, its_c, n_idle = explore_local(u_inc, sig_c, sig, mu, v_cap if v_cap > 0 else warm_ip, r_cyc)
              it += its_c; Sip = None
              events.append(('local-idle', n_idle))
            else:
              # 2026-11-29 local CYC_FROM=work: start the excursion from the current LFDDP working plan U instead of the true
              # incumbent (the incumbent only moves on true-metric progress, so partial contact progress is discarded and a
              # do-nothing incumbent makes every cycle re-explore from scratch); CYC_FROM=stale: only while r_inc >= r_start
              _cf = os.environ.get('CYC_FROM', '')
              _use_w = _cf == 'work' or (_cf == "stale" and r_inc >= 0.999 * r0)
              Xr, Ur, Cr = cycle_start(U if _use_w else u_inc, sig_c, v_restart or restart)
              if _cf: events.append(('cyc-from', 'work' if _use_w else 'inc'))
              Sip, hand, its_c = explore(Ur, Xr, Cr, sig_c, 0, v_cap if v_cap > 0 else warm_ip,
                                         v_stall if v_stall > 0 else None, r_cyc if v_guard else None, v_guard >= 2, ip_ro == 'lqr',
                                         min(total_budget - 10, total_budget + bx + v_budget * n_v - (ip_its - ip_free) - it) if v_guard >= 3 else None,
                                         ip_hess_cyc)
              ip_its += its_c
            prod = r_inc < r_cyc or v_reset == 'always'
            cyc_log.append(dict(cyc=n_v, it=it, sig=sig_c, its=its_c, hand=hand, start=r_cyc, after_ip=r_inc, jc=jc,
                                accs=[round(a_, 3) for a_ in accs]))
            events.append(('vcycle-' + hand, it, its_c, sig_c, round(r_cyc, 4), round(r_inc, 4)))
            if hand == 'done' or r_inc <= stop_tol:
              reason = 'done'; break
            if prod:   # restart the model ladder at the coarse level (PIP's hand-off decision, as after the first exploration)
              sig, mu, boosts = (sig, mu, 0) if v_local else (sig_c, mu0, 0)   # local: the fine stages never left the fine level
              if sig > sig_min * 1.0001 and abs(sgoal(u_inc, sig) - sgoal(u_inc, sig_min)) > kappa * r_inc:
                sig = sig * 0.1
              else:
                boosts = 1
              P = Pof(boosts, sig)
              X, U, C = start_point(Sip, sig, hf_later)
            else:      # nothing found: keep the fine model, next cycle one level coarser
              jc += 1; r_cyc = None
              if v_level not in ('acc', 'tr') and jc > v_up:
                reason = 'exhausted'; break
              X, U, C = start_point(None, sig, hf_later)
              # force the next exhaustion check immediately
            P = Pof(boosts, sig); J = float(S._cost(X, U, C, toB(P), toB(jp.asarray(mu)))); reg = reg0
            last_acc = it if prod else it - stall; lam = jp.zeros((N, nx)); P_rec = None; last_change = it
            last_prog, r_prog = last_acc, r_inc
            continue
          else:
            reason = 'exhausted'; break
          U = u_inc; X, C = restart_point(U, sig, restart); P = Pof(boosts, sig); J = float(S._cost(X, U, C, toB(P), toB(jp.asarray(mu)))); reg = reg0
          last_acc = it; lam = jp.zeros((N, nx)); P_rec = None; last_change = it; last_prog, r_prog = it, r_inc
      if handoff == 'done' or r_inc <= stop_tol:
        reason = 'done'
      if reexplore:
        events.append(('rx-count', n_rx))
      return dict(ip_free=ip_free, u_work=U, r=r_inc, u=u_inc, reason=reason, handoff=handoff, sig=sig, mu=mu, boosts=boosts, P=P, events=events,
                  trace=trace, cycles=n_v, fine_cycles=n_cycle, cyc_log=cyc_log, streams=streams, its_ok=its_ok, t_ok=t_ok,
                  it=it, ip_its=ip_its, hist=_rh + [(ip_its + it, round(time.perf_counter() - _t_rr, 1), round(float(r_inc), 5))])

    try:
      best = run_round(U_from, False)
    except _StopFirst:
      continue
    tot_it, tot_ip = best['it'], best['ip_its']
    reason_r0 = best['reason']
    r_round0 = float(best['r']); u_round0 = np.asarray(best['u'])
    ev_r0 = [e_ for e_ in best['events'] if str(e_[0]).startswith(('reexplore', 'rx-', 'handoff'))] if reexplore else None   # round-0 hand-off / re-exploration events (the row's events are the BEST round's)   # 2026-11-25: plan entering the first LPEC round (C3)
    # branch-step fallback: every smoothed level is exhausted short of the goal.  The best plan of all rounds is the
    # incumbent (monotone); a round is accepted if it lowers the best true goal by the fraction tau.  With --lpec-par k,
    # the next k trust radii of the shrink sequence (D, D/2.5, D/6.25) are tried at once, as concurrent rounds.
    # 2026-11-29 pm LPEC_MAXR (opt-in): skip LPEC rounds while the best true goal is above this value (full stack /
    # capsule stack: 0 LPEC solves in 321 runs starting > 0.1; the rounds cost ~25-30% of a miss's wall time)
    _lpec_maxr = float(os.environ.get('LPEC_MAXR', 'inf') or 'inf')
    if lpec and best['r'] > _lpec_maxr: print(f'LPEC_MAXR: skip LPEC rounds (best {best["r"]:.4f} > {_lpec_maxr})', flush=True)
    if lpec and best['reason'] == 'itercap': print('ITER_CAP: skip LPEC rounds', flush=True)
    while lpec and best['r'] >= 0.01 and best['r'] <= _lpec_maxr and len(lp_log) < lpec and best['reason'] not in ('rx-exit', 'itercap'):
      if lp_step is None:
        if os.environ.get('LPEC_EXT') == '1':   # 2026-11-24: extended LPEC (candidate press + release branches; use --lpec-solver grb)
          sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'handoff_2026-11-24_pace', 'scripts'))
          from lpec_step_ext import make_lpec
        else:
          from lpec_step import make_lpec
        _grb_step = make_lpec(task, S, truem, lms_d)
        if lpec_solver == 'fast':   # Gurobi MILP chooses the branches; the structured (parallel-in-time) QP gives the step
          from lpec_fast import make_lpec_fast
          _fast = make_lpec_fast(task, S, truem, lms_d)
          def lp_step(u_, D_):
            br = _grb_step(u_, D_, branch_only=True)
            if br['nbi'] == 0 or br.get('zs') is None:
              return br
            z_ = np.zeros((S.N, S.G.shape[0]))
            for b_, (k_, j_) in enumerate(br['bi']):
              z_[k_, j_] = br['zs'][b_]
            rf = _fast(u_, D_, mode='milp', milp_z=z_)
            if rf['ok']:
              rf['time'] += br['time']; rf['msg'] = 'fast ' + rf['msg']
              return rf
            rg_ = _grb_step(u_, D_); rg_['msg'] = 'fallback (IP not converged) ' + str(rg_.get('msg'))
            return rg_
        else:
          lp_step = _grb_step
      k_par = max(1, min(lpec_par, 3 - lp_shrink, lpec - len(lp_log)))
      if lpec_par_lazy and lp_shrink == 0:   # first radius alone; the rest of the shrink sequence concurrently after a miss
        k_par = 1
      Ds = [lp_D / 2.5 ** i_ for i_ in range(k_par)]
      t_rnd = time.perf_counter(); steps = []; stop = None
      for D_ in Ds:
        stp = lp_step(np.asarray(best['u']), D_)
        ent = dict(delta=D_, nbi=stp['nbi'], t_lpec=round(stp['time'], 1))
        if stp['nbi'] == 0:
          ent['stop'] = 'B-stationary'; lp_log.append(ent); stop = True; break
        if stp.get('U1') is None:
          ent['stop'] = 'no step: ' + stp.get('msg', ''); lp_log.append(ent); stop = True; break
        ent.update(pressed=stp['pressed'], released=stp.get('released'), nrel=stp.get('nrel'), step_goal=round(stp['goal_true'], 4))
        steps.append((ent, stp['U1']))
        print(f"  LPEC round {len(lp_log) + len(steps)}: delta {D_:g}, {stp['nbi']} biactive, pressed {stp['pressed']}, step goal "
              f"{stp['goal_true']:.4f} ({stp['time']:.0f} s); best {best['r']:.4f}", flush=True)
      if not steps:
        break
      if len(steps) == 1:
        outs = [run_round(steps[0][1], True)]
      else:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(len(steps)) as ex_:
          outs = list(ex_.map(lambda su: run_round(su[1], True), steps))
      t_b = time.perf_counter() - t_rnd; r_ref = best['r']
      for (ent, _), o in zip(steps, outs):
        tot_it += o['it']; tot_ip += o['ip_its']
        ent.update(goal=round(o['r'], 4), t_round=round(t_b, 1), accepted=bool(o['r'] < (1.0 - tau) * r_ref), parallel=len(steps))
        ent['hist'] = o.get('hist')
        lp_log.append(ent)
      ob = min(outs, key=lambda o: o['r'])
      if ob['r'] < best['r']:
        best = ob
      acc = [i_ for i_, (ent, _) in enumerate(steps) if ent['accepted']]
      if acc:     # sequential rule: an accepted step keeps its radius and resets the shrink count
        lp_D = Ds[acc[0]]; lp_shrink = 0
      else:
        lp_shrink += len(steps); lp_D = Ds[-1] / 2.5
        if lp_shrink > 2:
          lp_log[-1]['stop'] = 'no improvement'; break
      if stop:
        break
    r_inc, u_inc = best['r'], best['u']
    reason, handoff, sig, mu, boosts, P = (best[k_] for k_ in ('reason', 'handoff', 'sig', 'mu', 'boosts', 'P'))
    events, trace, n_v, n_cycle, cyc_log, streams = (best[k_] for k_ in ('events', 'trace', 'cycles', 'fine_cycles', 'cyc_log', 'streams'))
    its_ok, t_ok = best['its_ok'], best['t_ok']
    it, ip_its = tot_it, tot_ip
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
      np.savez(f"{os.environ['SAVE_DIR']}/{label}_{name}_{seed}.npz", us=np.asarray(u_inc), us_work=np.asarray(best['u_work']), us_r0=u_round0)   # us_work: final working plan of the best round (closure plan 4.3)
    if os.environ.get('SELECT', '') == 'cost':   # report the plain metric; keep the selection key
      sel_key = r_inc; r_inc = float(true_metric(QmC, g0C, x0C, toC(u_inc)))
    else:
      sel_key = None
    rob = None
    if _rob:   # report the plain metric, rho of the returned plan and the robust-key evaluations
      sel_key = r_inc; r_inc = float(true_metric(QmC, g0C, x0C, toC(u_inc)))
      rob = dict(rho=_rho(Qm, g0, x0, u_inc) if r_inc < 0.01 else None, n_eval=_rob_n[0], alpha=float(os.environ.get('ROB_ALPHA', '0.1')), extra=_rob_extra)
    _fine_ = float(true_fine(QmC, g0C, x0C, toC(u_inc)))
    _mu_ = float(true_mu(QmC, g0C, x0C, toC(u_inc)))   # 2026-11-30 ENS_MU read-out (-1 when off)   # 2026-11-30 JUDGE_FINE read-out (-1 when off)
    _vgv_ = float(true_valid(x0C, toC(u_inc)))
    _hgf_ = float(true_held(x0C, toC(u_inc)))   # 2026-11-30 HGUARD read-out (-1 when off)   # 2026-11-29 VGUARD read-out (max violation; <= 0 valid), reported always
    _mT = float(true_metric(QmC, g0C, x0C, toC(u_inc)))   # 2026-11-28: plain metric at t = T (differs from true_goal under HELD_SEL / SELECT)
    row = dict(select_key=sel_key, task=name, label=label, seed=seed, metric_T=_mT, vguard=_vg, valid=bool(_vgv_ <= 0), vg_viol=_vgv_, held_force=_hgf_, held_ok=bool(_hgf_ <= float(os.environ.get('HG_F', '0.02'))), judge_fine=_jf, fine_goal=_fine_, ens_mu_goal=_mu_, held_sel=_hk, true_goal=r_inc, true_ok=bool(r_inc < 0.01), it=it, ip_its=ip_its,
               its_ok=its_ok, t_ok=t_ok, reason=reason, handoff=handoff, time=t, diag=diag,
               timing={k_: round(v, 3) for k_, v in T.items()}, events=events, trace=trace, cfg=cfg,
               cycles=n_v, fine_cycles=n_cycle, cyc_log=cyc_log, streams=streams, lpec=lp_log, r_round0=r_round0, robust=rob, **({} if ev_r0 is None else dict(ev_r0=ev_r0, reason_r0=reason_r0)))
    print(json.dumps({k_: v for k_, v in row.items() if k_ not in ('trace', 'cfg', 'streams')}), flush=True)
    with open(out, 'a') as fo:
      fo.write(json.dumps(row) + '\n')
