"""Priced ghost forces on the MJX contact law, solved by IP-PAS.

Lifted multiple shooting (LMS) as in ``IppasLiftedMultipleShooting``:

    x+ = f(x, u, cf, E)          hard dynamics, lifted contact force cf
    cf = Phi_eps(x, u, E)        MJX's contact solve (SAP), hard consistency
    cf in friction cone / >= 0

plus, per contact pair i, a free-direction "ghost" force E_i (world frame),
applied equal and opposite between the pair's nearest points and seen by the
contact solve as an external force.  With E = 0 this is exactly LMS, so a plan
without ghost force is a trajectory of the MJX law.  The ghost is priced:

    price_i = rho * [ |E_i| (kappa0 + gap_i / ell)                     gap
                    + (c_i |E_i| - n_i . E_i)_+                        cone
                    + (max(mu f_n, |f_t|) |v_t| + f_t . v_t) dt / ell ]  dissipation

(c_i = 1/sqrt(1 + mu_i^2); n_i, gap_i, v_t from the pair's geometry at x).
The gap and cone prices pull the hand to the object and around to the side it
can push from; kappa0 > 0 makes the ghost vanish even at zero gap, where the
compliant MJX law must carry the force instead.

Schedule (scale set by the problem, no starts or seeds):
  rho_crit = largest price at which some ghost force still pays (one autodiff
             rollout from the do-nothing trajectory);
  Every phase starts from, and is judged on, the rollout of its controls AND ghost
  forces under the law (an exactly feasible point): an interior-point iterate can
  otherwise "reach the goal" through unconverged consistency rows.
  stage A:  lower rho from rho_crit until that rollout reaches the goal;
  stage B:  hold the goal (one-sided terminal penalty) and raise rho until the
            ghost carries less than ``rtol`` of the contact force;
  stage C:  walk the law's smoothing down with the ghost priced out.

Standalone: nothing in the package is modified (the package source hash that
keys the IP-PAS export cache is unchanged).
"""
import os, sys, time
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jp
import mujoco

from mujodico import mjx
from mujodico.examples.methods import util, IppasLiftedMultipleShooting
from mujodico.trajopt._src.fatrop_ref import ippas
from mujodico.trajopt._src.transcriptions import _extract_contact_indices, _Contact

MUB = 1.0   # friction of the condim-3 geometry copy (only sets the tangent basis scale)


def _condim3_copy(m0):
  import tempfile
  f = tempfile.NamedTemporaryFile(suffix='.mjb', delete=False); f.close()
  mujoco.mj_saveModel(m0, f.name, None)
  m3 = mujoco.MjModel.from_binary_path(f.name)
  os.unlink(f.name)
  m3.geom_condim[:] = 3
  m3.geom_friction[:, 0] = MUB
  m3.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
  return m3


class PricedLMS:
  """See module docstring.  ``solve(traj_init)`` returns a dict like the other methods."""

  def __init__(self, task, *, smoothing_scale=0.01, far_field_margin=0.01, match_lookahead=True,
               velocity_bound=5.0, max_iter=100, ell=0.1, kappa0=0.1, eps=1e-2, epsv=1e-3, reg=1e-5,
               diss=True, down=0.5, up=10 ** 0.5, ndown=12, nup=8, gtol=0.005, gcap=0.008,
               hold_w=1e7, rtol=1e-3, iters=100, clean=(1.0, 0.1, 0.01, 0.001), clean_iters=50,
               clean_mult=100.0, mu_init=1e-3, mu_min=1e-4, hess=(1.0, 0.0, 0.0), best_tol=0.01, reroll=True, state_bounds=True,
               verbose=False):
    self.cfg = {k: v for k, v in locals().items() if k not in ('self', 'task')}
    self.task = task
    self.verbose = verbose
    m0 = task.model
    cs = task.contact_smoothing * smoothing_scale
    self.contact_smoothing = cs
    model = mjx.put_model(m0, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=cs)
    impl = model.opt._impl
    if match_lookahead:
      impl = impl.replace(contact_lookahead_ref=float(cs))
    if far_field_margin is not None:
      impl = impl.replace(contact_far_field_margin=float(far_field_margin))
    model = model.replace(opt=model.opt.replace(_impl=impl))
    data = mjx.make_data(model, impl=model.impl)
    cf_addr, contacts = _extract_contact_indices(model)
    elliptic = [c for c in contacts if c.type == _Contact.Type.ELLIPTIC]
    nq, nv, nu = model.nq, model.nv, model.nu
    ncf = int(cf_addr.size); nefc = data._impl.nefc
    # geometry copy: every pair exposes its normal and both tangent Jacobians
    model3 = mjx.put_model(_condim3_copy(m0), impl='jax', contact_approximation='conic')
    data3 = mjx.make_data(model3, impl=model3.impl)
    _, con3 = _extract_contact_indices(model3)
    d3 = jax.jit(mjx.fwd_position)(model3, data3)
    mo = mjx.put_model(m0, impl='jax', contact_approximation='conic')
    do = jax.jit(mjx.fwd_position)(mo, mjx.make_data(mo, impl=mo.impl))
    assert np.array_equal(np.asarray(d3._impl.contact.geom), np.asarray(do._impl.contact.geom))
    assert all(c.dim == 3 and c.type == _Contact.Type.PYRAMIDAL for c in con3)
    ncon = len(con3)
    rows3 = np.asarray([c.efc_index for c in con3])
    mu_true = np.where(np.asarray(do._impl.contact.dim) > 1, np.asarray(do._impl.contact.friction)[:, 0], 0.0)
    c_cone = jp.asarray(1.0 / np.sqrt(1.0 + mu_true ** 2)); mu_j = jp.asarray(mu_true)
    has_fric = bool((mu_true > 0).any()) and diss
    dt = float(m0.opt.timestep)
    self.nu, self.ncf, self.ncon, self.nq, self.nv = nu, ncf, ncon, nq, nv
    self.nx, self.N = task.nx, task.horizon
    self.nw = nw = nu + ncf + 3 * ncon
    qidx = task.quaternion_w_idxs

    def geom(x):
      """Pair geometry at x: gap (ncon,), frame (ncon,3,3) rows (n, t1, t2), frame Jacobians (ncon,3,nv)."""
      d = mjx.fwd_position(model3, data3.replace(qpos=x[:nq], qvel=x[nq:nq + nv]))
      J = d._impl.efc_J
      Jn = 0.5 * (J[rows3] + J[rows3 + 1])
      Jt1 = (J[rows3] - J[rows3 + 1]) / (2 * MUB)
      Jt2 = (J[rows3 + 2] - J[rows3 + 3]) / (2 * MUB)
      return d._impl.contact.dist, d._impl.contact.frame.reshape(ncon, 3, 3), jp.stack([Jn, Jt1, Jt2], 1)

    def ghost_qfrc(x, E):
      _, fr, J = geom(x)
      f = jp.einsum('cij,cj->ci', fr, E.reshape(ncon, 3))
      return jp.einsum('cin,ci->n', J, f)

    def unpack(w):
      return w[:nu], w[nu:nu + ncf], w[nu + ncf:]

    def law(x, u, E, contact_smoothing=None):
      """Contact forces of the MJX law at (x, u) with the ghost as an external force."""
      m = model
      if contact_smoothing is not None:
        m = model.replace(opt=model.opt.replace(_impl=model.opt._impl.replace(contact_smoothing=contact_smoothing)))
      d = data.replace(qpos=x[:nq], qvel=x[nq:nq + nv], act=x[nq + nv:], ctrl=u, qfrc_applied=ghost_qfrc(x, E))
      d = mjx.forward(m, d)
      return d._impl.efc_force[cf_addr]

    def dynamics(x, w):
      u, cf, E = unpack(w)
      efc = jp.zeros(nefc).at[cf_addr].set(cf)
      d = data.replace(qpos=x[:nq], qvel=x[nq:nq + nv], act=x[nq + nv:], ctrl=u, qfrc_applied=ghost_qfrc(x, E))
      d = mjx.fwd_position(model, d); d = mjx.fwd_velocity(model, d)
      d = mjx.fwd_actuation(model, d); d = mjx.fwd_acceleration(model, d)
      d = d.tree_replace({'qfrc_constraint': d._impl.efc_J.T @ efc, '_impl.efc_force': efc, 'qacc': None})
      d = mjx.euler(model, d) if model.opt.integrator == mjx.IntegratorType.EULER else mjx.implicit(model, d)
      return jp.concatenate((d.qpos, d.qvel, d.act))

    def stage_equality(x, w, x_next=None, contact_smoothing=None):
      u, cf, E = unpack(w)
      return cf - law(x, u, E, contact_smoothing)

    def prices(x, E):
      """Per pair: (|E|, gap price, cone price, dissipation price), each per unit rho."""
      E = E.reshape(ncon, 3)
      gap, fr, J = geom(x)
      f = jp.einsum('cij,cj->ci', fr, E)
      nrm = jp.sqrt(jp.sum(E * E, 1) + eps ** 2)
      pg = (nrm - eps) * (kappa0 + jp.maximum(gap, 0.0) / ell)
      fn = f[:, 0]; neg = jp.maximum(-fn, 0.0)
      pc1 = nrm - jp.sqrt(fn * fn + eps ** 2) + 2.0 * neg * neg / (neg + eps)     # frictionless: |E| - n.E
      z = jp.maximum(c_cone * (nrm - eps) - fn, 0.0)
      pc = jp.where(c_cone >= 1.0, pc1, z * z / (z + eps))
      if has_fric:
        v = x[nq:nq + nv]
        vt = jp.stack([J[:, 1] @ v, J[:, 2] @ v], 1)
        ft = f[:, 1:]
        ftn = jp.sqrt(jp.sum(ft * ft, 1) + eps ** 2) - eps
        a_ = mu_j * jp.maximum(fn, 0.0)
        mx = 0.5 * (a_ + ftn + jp.sqrt((a_ - ftn) ** 2 + eps ** 2) - eps)
        vtn = jp.sqrt(jp.sum(vt * vt, 1) + epsv ** 2) - epsv
        pd = jp.where(mu_j > 0, jp.maximum(mx * vtn + jp.sum(ft * vt, 1), 0.0) * dt / ell, 0.0)
      else:
        pd = jp.zeros(ncon)
      return nrm - eps, pg, pc, pd

    def goal(x, p):
      return util.state_cost(p.Q, p.x_goal, x, qidx)

    def stage_cost(x, w, prm):
      p = prm['p']
      u, cf, E = unpack(w)
      _, pg, pc, pd = prices(x, E)
      return (util.state_cost(p.Q, p.x_goal, x, qidx) + util.control_cost(p.R, p.u_ref, u)
              + prm['rho'] * jp.sum(pg + pc + pd) + reg * jp.sum(E * E))

    def terminal_cost(x, prm):
      p = prm['p']
      over = jp.maximum(goal(x, p) - prm['gcap'], 0.0)
      return util.state_cost(p.Qf, p.x_goal, x, qidx) + prm['hold_w'] * over * over

    # bounds as slack-backed inequalities (as in the LMS wrapper)
    x_lb = np.full(task.nx, -np.inf); x_ub = np.full(task.nx, np.inf)
    if state_bounds:
      # Joint ranges as hard bounds: the lifted dynamics apply contact forces only, so a plan
      # that leans on a joint limit would not be a trajectory of the full law.
      tl, tu = (np.asarray(b, float) for b in task.x_bounds)
      x_lb, x_ub = np.maximum(x_lb, tl), np.minimum(x_ub, tu)
    if velocity_bound is not None:
      x_lb[nq:nq + nv] = np.maximum(x_lb[nq:nq + nv], -velocity_bound)
      x_ub[nq:nq + nv] = np.minimum(x_ub[nq:nq + nv], velocity_bound)
    u_lb, u_ub = task.u_bounds if task.u_bounds is not None else (np.full(nu, -np.inf), np.full(nu, np.inf))
    cf_lb = np.zeros(ncf)
    for c in elliptic:
      cf_lb[c.cf_index + 1:c.cf_index + c.dim] = -np.inf
    w_lb = np.concatenate([u_lb, cf_lb, np.full(3 * ncon, -np.inf)])
    w_ub = np.concatenate([u_ub, np.full(ncf + 3 * ncon, np.inf)])
    xl, xu = np.flatnonzero(np.isfinite(x_lb)), np.flatnonzero(np.isfinite(x_ub))
    wl, wu = np.flatnonzero(np.isfinite(w_lb)), np.flatnonzero(np.isfinite(w_ub))

    def stage_inequality(x, w):
      vals = [x[xl] - x_lb[xl], x_ub[xu] - x[xu], w[wl] - w_lb[wl], w_ub[wu] - w[wu]]
      cf = w[nu:nu + ncf]
      for c in elliptic:
        t = cf[c.cf_index + 1:c.cf_index + c.dim] / c.friction
        vals.append((cf[c.cf_index] ** 2 - t.dot(t))[None])
      return jp.concatenate(vals)

    n_ineq = xl.size + xu.size + wl.size + wu.size + len(elliptic)
    opts = ippas.IpPasOptions(max_iter=max_iter, record_trace=False,
                              watchdog_shortened_iter_trigger=0, mu_min=1e-2)
    self.solver = ippas.IpPasSolver(
        horizon=self.N, nx=self.nx, nw=nw, stage_cost=stage_cost, terminal_cost=terminal_cost,
        dynamics=dynamics, stage_equality=stage_equality, stage_inequality=stage_inequality,
        ineq_lb=np.zeros(n_ineq), ineq_ub=np.full(n_ineq, np.inf), hessian_mode='exact_lagrangian',
        linear_backend='pas', options=opts, eq_identity_cols=np.arange(nu, nu + ncf),
        check_state=np.asarray(task.x_0), equality_param='contact_smoothing', hessian_rows='all')

    def crit(p):
      """rho_crit and the do-nothing value of a unit ghost force (see module docstring)."""
      u0 = jp.zeros(nu)
      def roll(x, _):
        cf0 = law(x, u0, jp.zeros(3 * ncon))
        return dynamics(x, jp.concatenate([u0, cf0, jp.zeros(3 * ncon)])), (x, cf0)
      _, (xs0, cfs0) = jax.lax.scan(roll, p.x_0, None, length=self.N)
      cfs0 = jax.lax.stop_gradient(cfs0)
      def J(E):
        def body(x, a):
          cf0, Ek = a
          return dynamics(x, jp.concatenate([u0, cf0, Ek])), util.state_cost(p.Q, p.x_goal, x, qidx)
        xN, c = jax.lax.scan(body, p.x_0, (cfs0, E))
        return jp.sum(c) + util.state_cost(p.Qf, p.x_goal, xN, qidx)
      g = jax.grad(J)(jp.zeros((self.N, 3 * ncon))).reshape(self.N, ncon, 3)
      val = jp.sqrt(jp.sum(g * g, -1))
      d = -g / (val[..., None] + 1e-30)
      gap, fr, _ = jax.vmap(geom)(xs0)
      unit = kappa0 + jp.maximum(gap, 0.0) / ell + jp.maximum(c_cone[None] - jp.sum(fr[:, :, 0] * d, -1), 0.0)
      return jp.max(val / unit), jp.max(val)

    def roll(x0, us, Es, sm):
      """Controls and ghost forces rolled out under the law: states, law forces, per-pair prices."""
      def body(x, a):
        u, E = a
        cf = law(x, u, E, sm)
        return dynamics(x, jp.concatenate([u, cf, E])), (x, cf, prices(x, E)[0])
      xN, (X, cfs, nrm) = jax.lax.scan(body, x0, (us, Es))
      return jp.concatenate([X, xN[None]]), cfs, nrm

    self._roll = jax.jit(roll)
    self._crit = jax.jit(crit)
    self._diag = jax.jit(lambda xs, ws, sm: (
        jax.vmap(lambda x, w: prices(x, w[nu + ncf:]))(xs[:-1], ws),
        jax.vmap(lambda x, w: stage_equality(x, w, None, sm))(xs[:-1], ws)))
    self._goal = jax.jit(goal)
    self.update(task)

  def update(self, task):
    self.task = task
    self.params = util.TranscriptionParams(
        x_0=jp.asarray(task.x_0), x_goal=jp.asarray(task.x_goal), Q=jp.asarray(task.Q), Qf=jp.asarray(task.Qf),
        u_ref=jp.asarray(task.u_ref), R=jp.asarray(task.R))

  def _prm(self, rho, smoothing, hold, mu_init, mu_min):
    c = self.cfg
    f = lambda v: jp.asarray(float(v), jp.float64)
    return {'x0': jp.asarray(self.params.x_0), 'p': self.params, 'rho': f(rho),
            'gcap': f(c['gcap']), 'hold_w': f(c['hold_w'] if hold else 0.0),
            'contact_smoothing': f(self.contact_smoothing * smoothing),
            'mu_init': f(mu_init), 'mu_min': f(mu_min),
            'hessian_weights': jp.asarray(c['hess'], jp.float64), 'best_tol': f(c['best_tol'])}

  def solve(self, traj_init=None, probe=None):
    """``probe(xs, us) -> float``: optional per-phase check (e.g. true-law goal error)."""
    c = self.cfg; nu, ncf = self.nu, self.ncf
    N = self.N
    if traj_init is None:
      x = np.tile(np.asarray(self.task.x_0), (N + 1, 1)); w = np.zeros((N, self.nw))
    else:
      x = np.asarray(traj_init['xs'], np.float64)
      w = np.concatenate([np.asarray(traj_init['us'], np.float64), np.zeros((N, self.nw - nu))], 1)
    tic = time.perf_counter()
    rc, vmax = (float(q) for q in self._crit(self.params))
    self.rho_crit = rc
    hist = []; st = dict(x=x, w=w)

    def rolled(smoothing):
      """Replace the iterate by the ghost-inclusive rollout of its controls (exactly feasible)."""
      w = st['w']
      X, cfs, nrm = self._roll(jp.asarray(st['x'][0]), jp.asarray(w[:, :nu]), jp.asarray(w[:, nu + ncf:]),
                               jp.asarray(self.contact_smoothing * smoothing))
      X, cfs, nrm = np.asarray(X), np.asarray(cfs), np.asarray(nrm)
      if not np.isfinite(X).all():
        return None
      return X, np.concatenate([w[:, :nu], cfs, w[:, nu + ncf:]], 1), float(nrm.sum()), float(np.abs(cfs).sum())

    def one(tag, rho, smoothing, hold, iters, mu_init):
      if c['reroll'] and hist:
        r_ = rolled(smoothing)
        if r_ is not None:
          st['x'], st['w'] = r_[0], r_[1]
      S = self.solver.solve(self._prm(rho, smoothing, hold, mu_init, c['mu_min']), st['x'], st['w'], max_iter=iters)
      st['x'], st['w'] = np.array(S.cur.x), np.array(S.cur.w)
      xs, ws = st['x'], st['w']
      (nrm, pg, pc, pd), res = self._diag(jp.asarray(xs), jp.asarray(ws), jp.asarray(self.contact_smoothing * smoothing))
      nrm, pg, pc, pd, res = (np.asarray(q) for q in (nrm, pg, pc, pd, res))
      cfn = np.abs(ws[:, nu:nu + ncf]).sum()
      h = dict(tag=tag, rho=rho, smoothing=smoothing, hold=hold, it=int(S.it),
               status=ippas.STATUS_NAMES.get(int(S.status), str(int(S.status))),
               plan_goal=float(self._goal(jp.asarray(xs[-1]), self.params)),
               price_gap=float(pg.sum()), price_cone=float(pc.sum()), price_diss=float(pd.sum()),
               resid=float(np.abs(res).max()), t=time.perf_counter() - tic)
      # judged on the ghost-inclusive rollout of the controls, not on the (infeasible) iterate
      r_ = rolled(smoothing)
      if r_ is None:
        h.update(goal=float('inf'), ghost=float('inf'), cf=0.0, ghost_frac=1.0)
      else:
        h.update(goal=float(self._goal(jp.asarray(r_[0][-1]), self.params)), ghost=r_[2], cf=r_[3],
                 ghost_frac=r_[2] / max(r_[2] + r_[3], 1e-9))
      if probe is not None:
        h['probe'] = float(probe(xs, ws[:, :nu]))
        if h['probe'] < st.get('best', (np.inf,))[0]:   # keep the best verified phase
          st['best'] = (h['probe'], xs.copy(), ws.copy(), smoothing, len(hist))
      hist.append(h)
      if self.verbose:
        print('  %-2s rho %-9.3g sm %-6g hold %d it %3d %-10s plan %.4f | rollout: goal %.4f ghost %.2e (frac %.1e) cf %.2e | resid %.1e%s t %.0f' % (
            tag, rho, smoothing, hold, h['it'], h['status'][:10], h['plan_goal'], h['goal'], h['ghost'], h['ghost_frac'], h['cf'],
            h['resid'], '' if probe is None else ' true %.4f' % h['probe'], h['t']), flush=True)
      return h

    rho = rc
    for k in range(c['ndown']):                      # A: lower the price until the rollout reaches the goal
      rho *= c['down']
      h = one('A', rho, 1.0, False, c['iters'], c['mu_init'])
      if h['goal'] < c['gtol']:
        break
    hold = h['goal'] < c['gcap']
    for k in range(c['nup']):                        # B: hold the goal, raise the price until the ghost is gone
      if h['ghost_frac'] < c['rtol'] and h['goal'] < 0.01:
        break
      rho *= c['up']
      h = one('B', rho, 1.0, hold, c['iters'], c['mu_init'])
    for sm in c['clean']:                            # C: ghost priced out, smoothing down to the true law
      h = one('C', rho * c['clean_mult'], sm, hold, c['clean_iters'], c['mu_min'])
    if c['reroll']:
      r_ = rolled(c['clean'][-1] if c['clean'] else 1.0)
      if r_ is not None:
        st['x'], st['w'] = r_[0], r_[1]
    xs, ws = st['x'], st['w']
    out_best = None
    if 'best' in st:   # the phase whose controls did best under the caller's check (e.g. the true law)
      b = st['best']
      out_best = {'probe': b[0], 'xs': b[1], 'us': b[2][:, :nu], 'smoothing': b[3], 'phase': b[4]}
    return {'best': out_best,
            'xs': xs, 'us': ws[:, :nu], 'cfs': ws[:, nu:nu + ncf], 'ghost': ws[:, nu + ncf:], 'hist': hist,
            'rho_crit': rc, 'iterations': sum(q['it'] for q in hist), 'time': time.perf_counter() - tic,
            'status': hist[-1]['status']}
