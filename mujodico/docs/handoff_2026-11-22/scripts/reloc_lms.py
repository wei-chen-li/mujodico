"""Priced relocation on LMS + IP-PAS (component A of ../HANDOFF.md, section 4.A).

Lifted multiple shooting with, per stage, a kinematic jump r_t of the actuated joint
positions (velocities untouched):

    w_t     = (u_t, cf_t, r_t)
    x_{t+1} = f(x_t, u_t, cf_t),  then  q_a += r_t
    cf_t    = Phi_eps(x_t, u_t)                       (unchanged LMS consistency)
    |r_t|  <= r_cap  (runtime parameter: r_cap = 0 removes jumps without recompiling)
    cost   += rho * sum_j |r_tj|_delta (kappa0 + N_tj / f_ref) + reg |r_t|^2

N_tj = lifted normal load of the contact pairs that joint j moves (structural, from the
kinematic tree).  The planning dynamics, consistency and bounds are the wrapper's
(``IppasLiftedMultipleShooting.transcription``), so with r = 0 this is exactly LMS.

Standalone: nothing in the package is modified.
"""
import time
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jp

from mujodico import mjx
from mujodico.examples.methods import util, IppasLiftedMultipleShooting
from mujodico.trajopt._src.fatrop_ref import ippas
from mujodico.trajopt._src.transcriptions import _extract_contact_indices, _Contact


def actuated_joints(m):
  """qpos addresses, dof addresses and joint ids of joint-transmission actuators."""
  jids = [int(m.actuator_trnid[a, 0]) for a in range(m.nu) if m.actuator_trntype[a] == 0]
  return (np.asarray([m.jnt_qposadr[j] for j in jids]), np.asarray([m.jnt_dofadr[j] for j in jids]),
          np.asarray(jids))


def vmax_of(m, velocity_bound):
  """Per actuated joint speed scale: ctrlrange for velocity servos, else velocity_bound."""
  out = []
  for a in range(m.nu):
    if m.actuator_trntype[a] != 0:
      continue
    kv = m.actuator_gainprm[a, 0]
    servo = (m.actuator_biastype[a] == 1 and abs(m.actuator_biasprm[a, 1]) < 1e-12
             and abs(m.actuator_biasprm[a, 2] + kv) < 1e-9 and kv > 0)
    out.append(float(np.abs(m.actuator_ctrlrange[a]).max()) if servo and m.actuator_ctrllimited[a] else float(velocity_bound))
  return np.asarray(out)


B001 = [dict(smoothing=1, iters=100, hess=[1, 0, 0], mu_init=1e-3),
        dict(smoothing=1, iters=100, hess=[1, 0, 0], mu_init=1e-3, mu_min=1e-4, accept=True),
        dict(smoothing=0.1, iters=50, hess=[1, 0, 0], mu_init=1e-4, mu_min=1e-4, accept=True),
        dict(smoothing=0.01, iters=50, hess=[1, 0, 0], mu_init=1e-4, mu_min=1e-4, accept=True),
        dict(smoothing=0.001, iters=50, hess=[1, 0, 0], mu_init=1e-4, mu_min=1e-4, accept=True)]
LMS_KW = dict(gauss_newton=False, far_field_margin=0.01, velocity_bound=5.0, best_tol=0.01, match_lookahead=True)


class RelocLMS:

  def __init__(self, task, *, c_cap=10.0, kappa0=0.1, delta=1e-3, reg=1e-4, load_weight=True,
               state_bounds=True, velocity_bound=5.0, max_iter=100, hold_w=1e7, gcap=0.008,
               pen_guard=None, lms=None, verbose=False):
    self.cfg = {k: v for k, v in locals().items() if k not in ('self', 'task', 'lms')}
    self.verbose = verbose
    self.task = task
    self.lms = lms if lms is not None else IppasLiftedMultipleShooting(
        task, smoothing_schedule=B001, max_iter=100, **LMS_KW)
    trans = self.lms.transcription
    self.trans = trans
    m0 = task.model
    nq, nv, nu = m0.nq, m0.nv, m0.nu
    nx, N = trans.nx, trans.N
    ncf = trans.nw - nu
    qa, da, jids = actuated_joints(m0)
    na = qa.size
    self.nq, self.nv, self.nu, self.ncf, self.na, self.N, self.nx = nq, nv, nu, ncf, na, N, nx
    self.qa = qa
    self.nw = nw = nu + ncf + na
    self.vmax = vmax_of(m0, velocity_bound)
    self.dt = float(m0.opt.timestep)
    self.r_cap = c_cap * self.vmax * self.dt          # per joint
    # contacts -> joints that move them (structural)
    mo = mjx.put_model(m0, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=1e-3)
    cf_addr, contacts = _extract_contact_indices(mo)
    assert cf_addr.size == ncf
    do = jax.jit(mjx.fwd_position)(mo, mjx.make_data(mo, impl=mo.impl))
    geoms = np.asarray(do._impl.contact.geom)
    self.contacts = contacts
    def ancestors(b):
      out = set()
      while b != 0:
        out.add(int(b)); b = m0.body_parentid[b]
      return out
    A = np.zeros((na, len(contacts)))
    L = np.zeros((len(contacts), ncf))     # normal load of each contact from cf
    for i, c in enumerate(contacts):
      bodies = set()
      for g in geoms[i]:
        bodies |= ancestors(m0.geom_bodyid[g])
      for k, j in enumerate(jids):
        if m0.jnt_bodyid[j] in bodies:
          A[k, i] = 1.0
      if c.type == _Contact.Type.PYRAMIDAL:
        L[i, c.cf_index:c.cf_index + 2 * (c.dim - 1)] = 1.0
      else:
        L[i, c.cf_index] = 1.0
    self.A, self.L = A, L
    self.contact_geoms = geoms
    AL = jp.asarray(A @ L)                  # (na, ncf): load of joint j
    self.AL = AL
    qidx = task.quaternion_w_idxs

    def unpack(w):
      return w[:nu], w[nu:nu + ncf], w[nu + ncf:]

    def dynamics(x, w):
      u, cf, r = unpack(w)
      xn = trans.dynamics(x, jp.concatenate([u, cf]))
      return xn.at[qa].add(r)

    def stage_equality(x, w, x_next=None, contact_smoothing=None):
      return trans.stage_equality(x, w[:nu + ncf], None, contact_smoothing)

    def absd(r):
      return jp.sqrt(r * r + delta ** 2) - delta

    def price(w, f_ref):
      _, cf, r = unpack(w)
      Nj = AL @ cf if load_weight else jp.zeros(na)
      return jp.sum(absd(r) * (kappa0 + Nj / f_ref))

    def goal(x, p):
      return util.state_cost(p.Q, p.x_goal, x, qidx)

    def stage_cost(x, w, prm):
      _, _, r = unpack(w)
      return (trans.stage_cost(x, w[:nu + ncf], prm['p']) + prm['rho'] * price(w, prm['f_ref'])
              + prm['reg'] * jp.sum(r * r))

    def terminal_cost(x, prm):
      over = jp.maximum(goal(x, prm['p']) - prm['gcap'], 0.0)
      return trans.terminal_cost(x, prm['p']) + prm['hold_w'] * over * over

    x_lb, x_ub = (np.array(b, float) for b in trans.x_bounds)
    if not state_bounds:
      x_lb[:] = -np.inf; x_ub[:] = np.inf
    if velocity_bound is not None:
      x_lb[nq:nq + nv] = np.maximum(x_lb[nq:nq + nv], -velocity_bound)
      x_ub[nq:nq + nv] = np.minimum(x_ub[nq:nq + nv], velocity_bound)
    w_lb, w_ub = (np.asarray(b, float) for b in trans.w_bounds)
    xl, xu = np.flatnonzero(np.isfinite(x_lb)), np.flatnonzero(np.isfinite(x_ub))
    wl, wu = np.flatnonzero(np.isfinite(w_lb)), np.flatnonzero(np.isfinite(w_ub))
    rcap0 = jp.asarray(self.r_cap)

    def stage_inequality(x, w, ip=None):
      cap = rcap0 * (1.0 if ip is None else ip['r_scale'])
      _, _, r = unpack(w)
      return jp.concatenate([x[xl] - x_lb[xl], x_ub[xu] - x[xu], w[wl] - w_lb[wl], w_ub[wu] - w[wu],
                             trans.stage_inequality(x, w[:nu + ncf]), cap - r, cap + r])

    if pen_guard is not None:
      # tunnel guard: signed distance of every pair that an actuated joint moves >= -pen_guard
      act_pairs = np.flatnonzero(A.sum(0) > 0)
      mg = mjx.put_model(m0, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=1e-3)
      dg = mjx.make_data(mg, impl=mg.impl)
      def pair_dist(x):
        return mjx.fwd_position(mg, dg.replace(qpos=x[:nq]))._impl.contact.dist[act_pairs]
      base_ineq = stage_inequality
      def stage_inequality(x, w, ip=None):
        return jp.concatenate([base_ineq(x, w, ip), pair_dist(x) + pen_guard])
      self.pair_dist = jax.jit(jax.vmap(pair_dist))

    n_ineq = jax.eval_shape(stage_inequality, jp.zeros(nx), jp.zeros(nw)).size
    opts = ippas.IpPasOptions(max_iter=max_iter, record_trace=False, watchdog_shortened_iter_trigger=0, mu_min=1e-2)
    self.solver = ippas.IpPasSolver(
        horizon=N, nx=nx, nw=nw, stage_cost=stage_cost, terminal_cost=terminal_cost,
        dynamics=dynamics, stage_equality=stage_equality, stage_inequality=stage_inequality,
        ineq_lb=np.zeros(n_ineq), ineq_ub=np.full(n_ineq, np.inf), hessian_mode='exact_lagrangian',
        linear_backend='pas', options=opts, eq_identity_cols=np.arange(nu, nu + ncf),
        check_state=np.asarray(task.x_0), equality_param='contact_smoothing', ineq_param='ineq',
        hessian_rows='all')

    true_step = trans.true_step

    def roll(x0, us, rs, eps, full):
      """Controls and jumps rolled out under the law at smoothing eps (full: every constraint
      force, as MuJoCo; else contact forces only, as the planning dynamics)."""
      def body(x, a):
        u, r = a
        if full:
          xn, cf = true_step(x, u, eps)
          xn = xn.at[qa].add(r)
        else:
          cf = -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]), None, eps)
          xn = dynamics(x, jp.concatenate([u, cf, r]))
        return xn, (x, cf)
      xN, (X, cfs) = jax.lax.scan(body, x0, (us, rs))
      return jp.concatenate([X, xN[None]]), cfs

    self._roll = jax.jit(roll, static_argnums=4)

    def J_of_r(rs, x0, us, eps, p):
      X, _ = roll(x0, us, rs, eps, False)
      c = jax.vmap(lambda x, u: trans.stage_cost(x, jp.concatenate([u, jp.zeros(ncf)]), p))(X[:-1], us)
      return jp.sum(c) + trans.terminal_cost(X[-1], p)

    self._gradJ = jax.jit(jax.grad(J_of_r))
    self._J = jax.jit(J_of_r)
    self._goal = jax.jit(goal)
    self._loads = jax.jit(jax.vmap(lambda cf: AL @ cf))
    self.update(task)

  def update(self, task):
    self.task = task
    self.lms.update(task)
    self.params = self.trans.params

  # ------------------------------------------------------------------ helpers
  def eps(self, smoothing):
    return jp.asarray(self.trans.contact_smoothing * smoothing)

  def roll(self, x0, us, rs=None, smoothing=1.0, full=True):
    rs = np.zeros((len(us), self.na)) if rs is None else rs
    X, cfs = self._roll(jp.asarray(x0), jp.asarray(us), jp.asarray(rs), self.eps(smoothing), full)
    return np.asarray(X), np.asarray(cfs)

  def goal_of(self, x):
    c = float(self._goal(jp.asarray(x), self.params))
    return c if np.isfinite(c) else np.inf

  def grad_r(self, x0, us, rs=None, smoothing=1.0):
    rs = np.zeros((len(us), self.na)) if rs is None else rs
    return np.asarray(self._gradJ(jp.asarray(rs), jp.asarray(x0), jp.asarray(us), self.eps(smoothing), self.params))

  def J(self, x0, us, rs=None, smoothing=1.0):
    rs = np.zeros((len(us), self.na)) if rs is None else rs
    return float(self._J(jp.asarray(rs), jp.asarray(x0), jp.asarray(us), self.eps(smoothing), self.params))

  def prm(self, *, rho, smoothing, hold=False, mu_init=1e-3, mu_min=1e-4, r_scale=1.0, f_ref=1.0, reg=None,
          hess=(1.0, 0.0, 0.0)):
    c = self.cfg
    f = lambda v: jp.asarray(float(v), jp.float64)
    return {'x0': jp.asarray(self.params.x_0), 'p': self.params, 'rho': f(rho), 'f_ref': f(f_ref),
            'reg': f(c['reg'] if reg is None else reg), 'gcap': f(c['gcap']), 'hold_w': f(c['hold_w'] if hold else 0.0),
            'contact_smoothing': self.eps(smoothing), 'mu_init': f(mu_init), 'mu_min': f(mu_min),
            'hessian_weights': jp.asarray(hess, jp.float64), 'ineq': {'r_scale': f(r_scale)}}

  def rolled_iterate(self, x0, w, smoothing):
    """The jump-inclusive rollout (planning dynamics) of w's controls and jumps: an exactly
    feasible LMS point."""
    nu, ncf = self.nu, self.ncf
    X, cfs = self.roll(x0, w[:, :nu], w[:, nu + ncf:], smoothing, full=False)
    if not np.isfinite(X).all():
      return None
    return X, np.concatenate([w[:, :nu], cfs, w[:, nu + ncf:]], 1)

  def diag(self, xs, w):
    """Jump diagnostics: share, travel per joint, clusters per joint, jumps while loaded."""
    nu, ncf = self.nu, self.ncf
    r = w[:, nu + ncf:]
    dq = np.diff(xs[:, self.qa], axis=0)
    real = np.abs(dq - r)
    jt = np.abs(r).sum(0)
    share = float(np.abs(r).sum() / max(np.abs(r).sum() + real.sum(), 1e-12))
    on = np.abs(r) > 1e-3
    clusters = [int(((np.diff(on[:, j].astype(int)) == 1).sum()) + int(on[0, j])) for j in range(self.na)]
    # share of jump travel within the 3 largest clusters per joint
    c3 = []
    for j in range(self.na):
      runs, cur = [], 0.0
      for t in range(len(r)):
        if on[t, j]:
          cur += abs(r[t, j])
        elif cur:
          runs.append(cur); cur = 0.0
      if cur: runs.append(cur)
      c3.append(float(sum(sorted(runs)[-3:]) / max(sum(runs), 1e-12)) if runs else 1.0)
    loads = np.asarray(self._loads(jp.asarray(w[:, nu:nu + ncf])))
    loaded = float((np.abs(r) * (loads > 1e-2)).sum() / max(np.abs(r).sum(), 1e-12))
    return dict(share=share, jump_travel=jt.round(4).tolist(), real_travel=real.sum(0).round(4).tolist(),
                clusters=clusters, top3=np.round(c3, 3).tolist(), loaded_frac=loaded)

  # ------------------------------------------------------------------ phases
  def phase(self, st, tag, *, rho, smoothing, iters, hold=False, mu_init=1e-3, mu_min=1e-4, r_scale=1.0,
            f_ref=1.0, reroll=True, probe=None, hist=None, reg=None):
    """One IP-PAS phase from the jump-inclusive rollout of st's iterate; judged on rollouts."""
    tic = time.perf_counter()
    if reroll:
      r_ = self.rolled_iterate(st['x'][0], st['w'], smoothing)
      if r_ is not None:
        st['x'], st['w'] = r_
    S = self.solver.solve(self.prm(rho=rho, smoothing=smoothing, hold=hold, mu_init=mu_init, mu_min=mu_min,
                                   r_scale=r_scale, f_ref=f_ref, reg=reg), st['x'], st['w'], max_iter=iters)
    x, w = np.array(S.cur.x), np.array(S.cur.w)
    nu, ncf = self.nu, self.ncf
    if r_scale == 0:
      w[:, nu + ncf:] = 0.0
    st['x'], st['w'] = x, w
    h = dict(tag=tag, rho=rho, smoothing=smoothing, hold=hold, r_scale=r_scale, it=int(S.it),
             status=ippas.STATUS_NAMES.get(int(S.status), str(int(S.status))),
             plan_goal=self.goal_of(x[-1]))
    # jump-inclusive full-law rollout at this smoothing, and the true law (eps = 0) with and without jumps
    X, _ = self.roll(x[0], w[:, :nu], w[:, nu + ncf:], smoothing, full=True)
    h['goal'] = self.goal_of(X[-1]) if np.isfinite(X).all() else np.inf
    Xt, _ = self.roll(x[0], w[:, :nu], w[:, nu + ncf:], 0.0, full=True)
    h['true_goal_jump'] = self.goal_of(Xt[-1]) if np.isfinite(Xt).all() else np.inf
    X0, _ = self.roll(x[0], w[:, :nu], None, 0.0, full=True)
    h['true_goal'] = self.goal_of(X0[-1]) if np.isfinite(X0).all() else np.inf
    h.update(self.diag(x, w))
    h['t'] = time.perf_counter() - tic
    if hist is not None:
      hist.append(h)
    if h['true_goal'] < st.get('best', (np.inf,))[0]:
      st['best'] = (h['true_goal'], x.copy(), w.copy(), smoothing, len(hist or []) - 1)
    if self.verbose:
      print('  %-3s rho %-9.3g sm %-6g cap %-4g hold %d it %3d %-10s plan %.4f | jump-roll %.4f true+j %.4f true %.4f | share %.3f cl %s loaded %.2f t %.1f' % (
          tag, rho, smoothing, r_scale, hold, h['it'], h['status'][:10], h['plan_goal'], h['goal'], h['true_goal_jump'],
          h['true_goal'], h['share'], h['clusters'], h['loaded_frac'], h['t']), flush=True)
    return h

  def phase_lms(self, st, tag, *, smoothing, iters, mu_init=1e-4, mu_min=1e-4, hist=None):
    """Jumps off: plain LMS (the discovery solver) from the jump-free rollout of the controls."""
    tic = time.perf_counter()
    nu, ncf = self.nu, self.ncf
    w0 = st['w'].copy(); w0[:, nu + ncf:] = 0.0
    r_ = self.rolled_iterate(st['x'][0], w0, smoothing)
    if r_ is not None:
      st['x'], st['w'] = r_
    lms = self.lms
    S = lms.solver.solve(lms._params(dict(smoothing=smoothing, mu_init=mu_init, mu_min=mu_min, hess=[1, 0, 0])),
                         st['x'], st['w'][:, :nu + ncf], max_iter=iters)
    x, w = np.array(S.cur.x), np.array(S.cur.w)
    st['x'], st['w'] = x, np.concatenate([w, np.zeros((len(w), self.na))], 1)
    X0, _ = self.roll(x[0], w[:, :nu], None, 0.0, full=True)
    h = dict(tag=tag, rho=0.0, smoothing=smoothing, hold=False, r_scale=0.0, it=int(S.it),
             status=ippas.STATUS_NAMES.get(int(S.status), str(int(S.status))), plan_goal=self.goal_of(x[-1]))
    Xs, _ = self.roll(x[0], w[:, :nu], None, smoothing, full=True)
    h['goal'] = self.goal_of(Xs[-1]) if np.isfinite(Xs).all() else np.inf
    h['true_goal'] = h['true_goal_jump'] = self.goal_of(X0[-1]) if np.isfinite(X0).all() else np.inf
    h.update(share=0.0, clusters=[0] * self.na, loaded_frac=0.0)
    h['t'] = time.perf_counter() - tic
    if hist is not None:
      hist.append(h)
    if h['true_goal'] < st.get('best', (np.inf,))[0]:
      st['best'] = (h['true_goal'], x.copy(), st['w'].copy(), smoothing, len(hist or []) - 1)
    if self.verbose:
      print('  %-3s sm %-6g it %3d %-10s plan %.4f | roll %.4f true %.4f t %.1f' % (
          tag, smoothing, h['it'], h['status'][:10], h['plan_goal'], h['goal'], h['true_goal'], h['t']), flush=True)
    return h

  def init_from_plan(self, xs_plan, us, smoothing=1.0):
    """Stalled plan: true-law rollout of the controls; iterate = planning-law rollout (r = 0)."""
    w = np.concatenate([us, np.zeros((len(us), self.ncf + self.na))], 1)
    r_ = self.rolled_iterate(np.asarray(xs_plan[0]), w, smoothing)
    return {'x': r_[0], 'w': r_[1]}

  def f_ref_of(self, w):
    n = self.L @ w[:, self.nu:self.nu + self.ncf].T
    n = n[n > 1e-3]
    return float(n.mean()) if n.size else 1.0

  def crit(self, x0, us, smoothing, f_ref, w=None):
    G = self.grad_r(x0, us, None, smoothing)
    load = np.zeros_like(G) if w is None or not self.cfg['load_weight'] else np.asarray(self._loads(jp.asarray(w[:, self.nu:self.nu + self.ncf])))
    return float(np.max(np.abs(G) / (self.cfg['kappa0'] + load / f_ref))), G

  def pipeline(self, xs_plan, us, *, down=0.5, up=10 ** 0.5, ndown=12, nup=8, gtol=0.005, stol=1e-3, iters=100,
               clean=(1.0, 0.1, 0.01, 0.001), clean_iters=50, rho0=None, crit_floor=1e-6, homotopy='price',
               caps=(1.0, 0.3, 0.1, 0.03, 0.0)):
    """Stages A (lower the price until the jump-inclusive rollout reaches the goal), B (hold the
    goal, raise the price / shrink the cap until jumps are gone), C (jumps off, smoothing walked
    down).  Returns dict(best=..., hist=...)."""
    tic = time.perf_counter()
    st = self.init_from_plan(xs_plan, us)
    f_ref = self.f_ref_of(st['w'])
    x0 = st['x'][0]
    rc, G = self.crit(x0, us, 1.0, f_ref, st['w'])
    hist = []
    out = dict(rho_crit=rc, f_ref=f_ref, hist=hist)
    if self.verbose:
      print(f'  rho_crit {rc:.3g} f_ref {f_ref:.3g} |G|max {np.abs(G).max():.3g}', flush=True)
    if rho0 is None and rc < crit_floor:
      out['note'] = 'no relocation pays'
      return out
    rho = rc if rho0 is None else rho0
    h = None
    for k in range(ndown):
      rho *= down
      h = self.phase(st, 'A', rho=rho, smoothing=1.0, iters=iters, f_ref=f_ref, hist=hist)
      if h['goal'] < gtol or h['true_goal'] < 0.01:
        break
    out['A_reached'] = bool(h['goal'] < gtol)
    hold = h['goal'] < self.cfg['gcap']
    if homotopy == 'price':
      for k in range(nup):
        if h['share'] < stol and h['goal'] < 0.01:
          break
        rho *= up
        h = self.phase(st, 'B', rho=rho, smoothing=1.0, iters=iters, hold=hold, f_ref=f_ref, hist=hist, mu_init=1e-3)
    else:   # cap homotopy at fixed price
      for cs in caps:
        h = self.phase(st, 'Bc', rho=rho, smoothing=1.0, iters=iters, hold=hold, f_ref=f_ref, hist=hist, r_scale=cs)
        if h['share'] < stol and h['goal'] < 0.01:
          break
    out['B_clean'] = bool(h['share'] < stol and h['goal'] < 0.01)
    for sm in clean:
      h = self.phase_lms(st, 'C', smoothing=sm, iters=clean_iters, hist=hist)
    out['time'] = time.perf_counter() - tic
    out['iterations'] = sum(q['it'] for q in hist)
    if 'best' in st:
      b = st['best']
      out['best'] = dict(true_goal=b[0], xs=b[1], us=b[2][:, :self.nu], rs=b[2][:, self.nu + self.ncf:], smoothing=b[3], phase=b[4])
    out['last'] = dict(xs=st['x'], us=st['w'][:, :self.nu], rs=st['w'][:, self.nu + self.ncf:])
    return out
