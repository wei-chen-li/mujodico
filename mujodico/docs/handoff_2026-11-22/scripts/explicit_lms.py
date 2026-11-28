"""Explicit consistency (component B of ../HANDOFF.md, section 4.B).  No nested contact solve.

B2 "explicit-consistency LMS": w = (u, cf); dynamics unchanged (LMS);
     0 = cf - gamma(J(q) v+(x, u, cf); q, eps) / dt,   v+ = M^-1 (M v_smooth + J^T cf dt)
B1 "velocity lifting": w = (u, vbar); x+ = (q (+) dt vbar, vbar, act+);
     0 = grad_SAP(vbar; x, u, eps) / (dt * mscale)     (nv rows, every constraint row)

The contact impulse gamma, the SAP cost gradient and the linearized free motion are MJX's own
(solver_sap.Context, _calc_constraint_impulse, _calc_cost_gradient), so a solution is exactly a
fixed point of the SAP solve (B2: on the contact rows; B1: on all rows).
Standalone: nothing in the package is modified.
"""
import time
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jp

from mujodico import mjx
from mujodico.mjx._src import solver_sap, small_la
from mujodico.mjx._src import forward as mjx_forward
from mujodico.examples.methods import util, IppasLiftedMultipleShooting
from mujodico.trajopt._src.fatrop_ref import ippas
from mujodico.trajopt._src.transcriptions import _extract_contact_indices, _Contact


def planning_model(task, cs, far_field_margin, lookahead_ref):
  model = mjx.put_model(task.model, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=cs)
  impl = model.opt._impl
  if lookahead_ref is not None:
    impl = impl.replace(contact_lookahead_ref=float(lookahead_ref))
  if far_field_margin is not None:
    impl = impl.replace(contact_far_field_margin=float(far_field_margin))
  return model.replace(opt=model.opt.replace(_impl=impl))


class ExplicitLMS:

  def __init__(self, task, *, variant='B2', smoothing_scale=0.01, far_field_margin=0.01, match_lookahead=True,
               velocity_bound=5.0, state_bounds=False, max_iter=100, best_tol=None, verbose=False):
    assert variant in ('B1', 'B2')
    self.variant, self.verbose, self.task = variant, verbose, task
    self.cfg = {k: v for k, v in locals().items() if k not in ('self', 'task')}
    m0 = task.model
    cs = task.contact_smoothing * smoothing_scale
    self.contact_smoothing = cs
    model = planning_model(task, cs, far_field_margin, cs if match_lookahead else None)
    self.model = model
    data = mjx.make_data(model, impl=model.impl)
    nq, nv, nu, na = m0.nq, m0.nv, m0.nu, m0.na
    nx, N = task.nx, task.horizon
    dt = float(m0.opt.timestep)
    cf_addr, contacts = _extract_contact_indices(model)
    elliptic = [c for c in contacts if c.type == _Contact.Type.ELLIPTIC]
    ncf = int(cf_addr.size)
    nefc = data._impl.nefc
    self.nq, self.nv, self.nu, self.ncf, self.N, self.nx = nq, nv, nu, ncf, N, nx
    qidx = task.quaternion_w_idxs
    # the wrapper's transcription (same planning model): LMS dynamics, true law, costs
    self.lms = IppasLiftedMultipleShooting(task, smoothing_schedule=[dict(smoothing=1, iters=1, hess=[1, 0, 0], mu_init=1e-3, mu_min=1e-4)],
                                           far_field_margin=far_field_margin, match_lookahead=match_lookahead,
                                           velocity_bound=velocity_bound, gauss_newton=False, max_iter=1)
    trans = self.trans = self.lms.transcription

    def m_eps(eps):
      return model if eps is None else model.replace(opt=model.opt.replace(_impl=model.opt._impl.replace(contact_smoothing=eps)))

    def pre(m, x, u):
      d = data.replace(qpos=x[:nq], qvel=x[nq:nq + nv], act=x[nq + nv:], ctrl=u)
      d = mjx.fwd_position(m, d); d = mjx.fwd_velocity(m, d)
      d = mjx.fwd_actuation(m, d); d = mjx.fwd_acceleration(m, d)
      return d

    def ctx_at(x, u, eps):
      m = m_eps(eps)
      d = pre(m, x, u)
      return solver_sap.Context.create(m, d), d

    def vplus_b2(ctx, cf):
      gam = jp.zeros(nefc).at[cf_addr].set(cf) * dt
      rhs = ctx.qM_qvel_smooth + small_la.mtv(ctx.efc_J, gam)
      return small_la.cho_solve(small_la.cho_factor(ctx.qM), rhs)

    if variant == 'B2':
      nw = nu + ncf
      dynamics = trans.dynamics

      def stage_equality(x, w, x_next=None, eps=None):
        u, cf = w[:nu], w[nu:]
        ctx, _ = ctx_at(x, u, eps)
        v = vplus_b2(ctx, cf)
        imp = solver_sap._calc_constraint_impulse(ctx.replace(qvel=v))
        return cf - imp[cf_addr] / dt

      w_lb, w_ub = (np.asarray(b, float) for b in trans.w_bounds)
    else:
      nw = nu + nv
      M0 = np.asarray(jax.jit(lambda x: ctx_at(x, jp.zeros(nu), None)[0].qM)(jp.asarray(task.x_0)))
      mscale = float(np.mean(np.diag(M0)))
      self.mscale = mscale

      def dynamics(x, w):
        u, vb = w[:nu], w[nu:]
        d = data.replace(qpos=x[:nq], qvel=x[nq:nq + nv], act=x[nq + nv:], ctrl=u)
        if na:
          d = mjx.fwd_actuation(model, mjx.fwd_velocity(model, mjx.fwd_position(model, d)))
          act_dot = d.act_dot
        else:
          act_dot = jp.zeros(0)
        d = mjx_forward._advance(model, d, act_dot, (vb - x[nq:nq + nv]) / dt)
        return jp.concatenate([d.qpos, d.qvel, d.act])

      def stage_equality(x, w, x_next=None, eps=None):
        u, vb = w[:nu], w[nu:]
        ctx, _ = ctx_at(x, u, eps)
        return solver_sap._calc_cost_gradient(ctx.replace(qvel=vb)) / (dt * mscale)

      u_lb, u_ub = (np.asarray(b, float) for b in trans.w_bounds)
      u_lb, u_ub = u_lb[:nu], u_ub[:nu]
      w_lb = np.concatenate([u_lb, np.full(nv, -np.inf)]); w_ub = np.concatenate([u_ub, np.full(nv, np.inf)])
    self.nw = nw
    self._ctx_at = ctx_at
    self._vplus_b2 = vplus_b2
    self._cf_addr = cf_addr

    x_lb, x_ub = (np.array(b, float) for b in trans.x_bounds)
    if not state_bounds:
      x_lb[:] = -np.inf; x_ub[:] = np.inf
    if velocity_bound is not None:
      x_lb[nq:nq + nv] = np.maximum(x_lb[nq:nq + nv], -velocity_bound)
      x_ub[nq:nq + nv] = np.minimum(x_ub[nq:nq + nv], velocity_bound)
    xl, xu = np.flatnonzero(np.isfinite(x_lb)), np.flatnonzero(np.isfinite(x_ub))
    wl, wu = np.flatnonzero(np.isfinite(w_lb)), np.flatnonzero(np.isfinite(w_ub))

    def stage_inequality(x, w):
      vals = [x[xl] - x_lb[xl], x_ub[xu] - x[xu], w[wl] - w_lb[wl], w_ub[wu] - w[wu]]
      if variant == 'B2':
        vals.append(trans.stage_inequality(x, w))
      return jp.concatenate(vals)

    def stage_cost(x, w, prm):
      return trans.stage_cost(x, jp.concatenate([w[:nu], jp.zeros(trans.nw - nu)]), prm['p'])

    def terminal_cost(x, prm):
      return trans.terminal_cost(x, prm['p'])

    n_ineq = jax.eval_shape(stage_inequality, jp.zeros(nx), jp.zeros(nw)).size
    opts = ippas.IpPasOptions(max_iter=max_iter, record_trace=False, watchdog_shortened_iter_trigger=0, mu_min=1e-2)
    self.solver = ippas.IpPasSolver(
        horizon=N, nx=nx, nw=nw, stage_cost=stage_cost, terminal_cost=terminal_cost,
        dynamics=dynamics, stage_equality=stage_equality, stage_inequality=stage_inequality,
        ineq_lb=np.zeros(n_ineq), ineq_ub=np.full(n_ineq, np.inf), hessian_mode='exact_lagrangian',
        linear_backend='pas', options=opts, eq_identity_cols=None,
        check_state=np.asarray(task.x_0), equality_param='contact_smoothing', hessian_rows='all')
    self.dynamics, self.stage_equality = dynamics, stage_equality
    self._eq_v = jax.jit(jax.vmap(stage_equality, in_axes=(0, 0, None, None)))
    self.update(task)

  def update(self, task):
    self.task = task
    self.lms.update(task)
    self.params = self.trans.params

  def prm(self, smoothing, mu_init, mu_min, hess=(1.0, 0.0, 0.0)):
    f = lambda v: jp.asarray(float(v), jp.float64)
    return {'x0': jp.asarray(self.params.x_0), 'p': self.params,
            'contact_smoothing': jp.asarray(self.contact_smoothing * smoothing),
            'mu_init': f(mu_init), 'mu_min': f(mu_min), 'hessian_weights': jp.asarray(hess, jp.float64)}

  def init_w(self, xs, us):
    """Initial w: B2 zero forces; B1 vbar = next-state velocity of the guess."""
    N, nu = self.N, self.nu
    if self.variant == 'B2':
      return np.concatenate([us, np.zeros((N, self.ncf))], 1)
    return np.concatenate([us, np.asarray(xs)[1:, self.nq:self.nq + self.nv]], 1)

  def goal_of(self, x):
    c = float(util.state_cost(self.task.Q, self.task.x_goal, x, self.task.quaternion_w_idxs))
    return c if np.isfinite(c) else np.inf

  def solve(self, sched, traj_init=None, probe=None):
    """Phases as in the wrapper (dicts: smoothing, iters, mu_init, mu_min, hess); each phase
    warm-starts the primal.  Returns xs, us, w, hist."""
    N = self.N
    if traj_init is None:
      xs = np.tile(np.asarray(self.task.x_0), (N + 1, 1)); us = np.zeros((N, self.nu))
    else:
      xs, us = traj_init
    w = self.init_w(xs, us)
    hist = []; tic = time.perf_counter()
    for ph in sched:
      t0 = time.perf_counter()
      S = self.solver.solve(self.prm(ph.get('smoothing', 1.0), ph.get('mu_init', 1e-3), ph.get('mu_min', 1e-2),
                                     ph.get('hess', (1.0, 0.0, 0.0))), xs, w, max_iter=ph['iters'])
      xs, w = np.array(S.cur.x), np.array(S.cur.w)
      h = dict(phase=ph, it=int(S.it), status=ippas.STATUS_NAMES.get(int(S.status), str(int(S.status))),
               plan_goal=self.goal_of(xs[-1]),
               resid=float(np.abs(np.asarray(self._eq_v(jp.asarray(xs[:-1]), jp.asarray(w), None,
                                                         jp.asarray(self.contact_smoothing * ph.get('smoothing', 1.0))))).max()),
               t=time.perf_counter() - t0)
      if probe is not None:
        h['probe'] = probe(xs, w[:, :self.nu])
      hist.append(h)
      if self.verbose:
        print('   ', {k: (round(v, 5) if isinstance(v, float) else v) for k, v in h.items() if k != 'phase'}, ph.get('smoothing'), flush=True)
    return dict(xs=xs, us=w[:, :self.nu], w=w, hist=hist, time=time.perf_counter() - tic,
                iterations=sum(h['it'] for h in hist))
