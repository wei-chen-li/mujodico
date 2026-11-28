"""Reformulated pricing: a free-direction contact force per pair, priced by gap AND direction.

Per contact pair i and step k the decision is a world-frame force F_i (3-vector)
applied between the pair's nearest points (equal and opposite on the two bodies,
through the point Jacobian, so dynamics stay hard).  Hard: gap(q+) >= 0.

  price_i = rho * [ |F_i| * gap_i(q+) / ell              (force across a gap)
                  + (c_i |F_i| - n_i(q) . F_i)_+ ]       (force outside the friction cone)

with n_i the pair normal and c_i = 1/sqrt(1 + mu_i^2) (mu_i = 0: frictionless).
Both terms vanish iff F_i lies in the pair's friction cone and acts at zero gap,
i.e. the rigid contact law (cone only; no stick/slip law for mu > 0).  The force
is never "harmful": the object can always get the force it wants, so it stays
on, and the two price gradients move the hand to close the gap and to the side
from which that force can be pushed.

usage: pw.py <Task> <a:b> <label> <out.jsonl> [key=value ...]
keys: rhos (ladder, default 13 values 1e-3..1e3) ell (0.1) eps (1e-2) reg (1e-5)
      iters (100) tol (1e-4) mu_warm (1e-3) gn (0) verbose (0) nodir (0) nogap (0)
"""
import os, sys, json, time
os.environ.setdefault('IPPAS_EXPORT', '')
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jp
import cyipopt
import mujoco

from mujodico import mjx
from mujodico.examples.methods import util, IppasLiftedMultipleShooting
from mujodico.examples.benchmark_ippas import make_task
from mujodico.trajopt._src.stagewise_nlp_model import StagewiseNLPModel
from mujodico.trajopt._src import abstract_nlp_model as anm
from mujodico.trajopt._src.transcriptions import _extract_contact_indices
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
import hard_tasks  # noqa: F401

name, rng_, label, out = sys.argv[1:5]
kv = dict(a.split('=') for a in sys.argv[5:])
RHOS = [float(q) for q in kv['rhos'].split(',')] if 'rhos' in kv else list(10.0 ** np.arange(-3, 3.01, 0.5))
ELL = float(kv.get('ell', 0.1)); EPS = float(kv.get('eps', 1e-2)); REG = float(kv.get('reg', 1e-5))
ITERS = int(kv.get('iters', 100)); TOL = float(kv.get('tol', 1e-4)); MU_WARM = float(kv.get('mu_warm', 1e-3))
GN = bool(int(kv.get('gn', 0))); VERB = int(kv.get('verbose', 0))
NODIR = bool(int(kv.get('nodir', 0))); NOGAP = bool(int(kv.get('nogap', 0)))
STOP = bool(int(kv.get('stop', 1))); NPOL = int(kv.get('npol', 0)); POL_ITERS = int(kv.get('pol_iters', 200)); POL_MULT = float(kv.get('pol_mult', 1.0))
XTOL = float(kv.get('xtol', 1e-3)); RTOL = float(kv.get('rtol', 1e-3))
SCHED = kv.get('sched', 'auto'); DOWN = float(kv.get('down', 0.5)); UP = float(kv.get('up', 3.1623)); NDOWN = int(kv.get('ndown', 12)); NUP = int(kv.get('nup', 8)); GTOL = float(kv.get('gtol', 0.005))
HOLD = bool(int(kv.get('hold', 1))); GCAP = float(kv.get('gcap', 0.008))
FRIC = bool(int(kv.get('fric', 1))); EPSV = float(kv.get('epsv', 1e-3))   # plan counts as exact when summed gap work [N m] and off-cone force [N] are below this
a, b = (int(v) for v in rng_.split(':')) if ':' in rng_ else (int(rng_), int(rng_) + 1)
MUB = 1.0   # basis friction of the condim-3 copy (only used to read tangent Jacobians)


class CB(anm._CyIpoptCallbacks):
  def intermediate(self, alg_mod, it, obj, inf_pr, inf_du, mu, *rest):
    self.last = dict(it=it, obj=obj, inf_pr=inf_pr, inf_du=inf_du, mu=mu)
    return True


def make_problem(nlp):
  cb = CB(nlp)
  lb, ub = anm._validate_bounds(nlp.var_bounds, nlp.num_vars)
  cl, cu = anm._validate_bounds(nlp.constraint_bounds, nlp.num_constraints)
  prob = cyipopt.Problem(n=nlp.num_vars, m=nlp.num_constraints, problem_obj=cb, lb=lb, ub=ub, cl=cl, cu=cu)
  cb._problem = prob
  return prob, cb


def relu_s(z, d):
  return 0.5 * (z + jp.sqrt(z * z + d * d))


class PW:
  def __init__(self, task):
    m0 = task.model
    # true friction per contact (0 for condim-1 pairs), from the original model
    mo = mjx.put_model(m0, impl='jax', contact_approximation='conic')
    do = jax.jit(mjx.fwd_position)(mo, mjx.make_data(mo, impl=mo.impl))
    dim0 = np.asarray(do._impl.contact.dim); fr0 = np.asarray(do._impl.contact.friction)[:, 0]
    mu_true = np.where(dim0 > 1, fr0, 0.0)
    # condim-3 pyramidal copy: every contact exposes normal and both tangent Jacobians
    m3 = mujoco.MjModel.from_binary_path(self._save(m0))
    m3.geom_condim[:] = 3; m3.geom_friction[:, 0] = MUB; m3.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    self.model = model = mjx.put_model(m3, impl='jax', contact_approximation='conic')
    self.data = data = mjx.make_data(model, impl=model.impl)
    cf_addr, contacts = _extract_contact_indices(model)
    d3 = jax.jit(mjx.fwd_position)(model, data)
    assert np.array_equal(np.asarray(d3._impl.contact.geom), np.asarray(do._impl.contact.geom)), 'contact order differs'
    assert all(c.dim == 3 and c.type.value == 'pyramidal' for c in contacts)
    self.ncon = ncon = len(contacts)
    self.rows = rows = np.asarray([c.efc_index for c in contacts])          # first of 4 rows per contact
    self.c_cone = jp.asarray(1.0 / np.sqrt(1.0 + mu_true ** 2)); self.mu_true = mu_true
    self.mu_j = jp.asarray(mu_true); self.has_fric = bool((mu_true > 0).any())
    global DT
    DT = float(m0.opt.timestep)
    self.nu = nu = task.nu; self.nx = task.nx; self.nw = nu + 3 * ncon; self.N = task.horizon
    nq, nv = model.nq, model.nv; nefc = data._impl.nefc
    self.task = task
    self.params = util.TranscriptionParams(
        x_0=jp.asarray(task.x_0), x_goal=jp.asarray(task.x_goal), Q=jp.asarray(task.Q), Qf=jp.asarray(task.Qf),
        u_ref=jp.asarray(task.u_ref), R=jp.asarray(task.R))
    qidx = task.quaternion_w_idxs

    def pos(x):
      d = mjx.fwd_position(model, data.replace(qpos=x[:nq], qvel=x[nq:nq + nv], act=x[nq + nv:]))
      return d
    def gap(x):
      return pos(x)._impl.contact.dist
    def frame_force(d, F):          # world forces (ncon,3) -> frame coords (ncon,3): (normal, t1, t2)
      fr = d._impl.contact.frame.reshape(ncon, 3, 3)
      return jp.einsum('cij,cj->ci', fr, F)
    def efc_from(f):                # frame force -> the 4 pyramid-edge coefficients (signed)
      e = jp.stack([f[:, 0] / 4 + f[:, 1] / (2 * MUB), f[:, 0] / 4 - f[:, 1] / (2 * MUB),
                    f[:, 0] / 4 + f[:, 2] / (2 * MUB), f[:, 0] / 4 - f[:, 2] / (2 * MUB)], 1)
      idx = (rows[:, None] + np.arange(4)[None]).ravel()
      return jp.zeros(nefc).at[idx].set(e.ravel())
    def step(x, w):
      u, F = w[:nu], w[nu:].reshape(ncon, 3)
      d = data.replace(qpos=x[:nq], qvel=x[nq:nq + nv], act=x[nq + nv:], ctrl=u)
      d = mjx.fwd_position(model, d)
      efc = efc_from(frame_force(d, F))
      d = mjx.fwd_velocity(model, d); d = mjx.fwd_actuation(model, d); d = mjx.fwd_acceleration(model, d)
      d = d.tree_replace({'qfrc_constraint': d._impl.efc_J.T @ efc, '_impl.efc_force': efc, 'qacc': None})
      if model.opt.integrator == mjx.IntegratorType.EULER:
        d = mjx.euler(model, d)
      else:
        d = mjx.implicit(model, d)
      return jp.concatenate((d.qpos, d.qvel, d.act))
    def prices(x, w, xn):           # per contact: (|F|, gap term, direction term)
      F = w[nu:].reshape(ncon, 3)
      f = frame_force(pos(x), F)
      nrm = jp.sqrt(jp.sum(F * F, 1) + EPS ** 2)
      g = jp.maximum(gap(xn), 0.0)
      pg = (nrm - EPS) * g / ELL
      # direction price, exactly zero on the cone (no reward for pushing):
      #  frictionless: |F| - n.F  written as (|F|_e - |f_n|_e) + 2 * pull part
      #  friction:     (c |F| - n.F)_+ with a positive part that is exactly 0 for z <= 0
      fn = f[:, 0]; neg = jp.maximum(-fn, 0.0)
      pd1 = nrm - jp.sqrt(fn * fn + EPS ** 2) + 2.0 * neg * neg / (neg + EPS)
      z = jp.maximum(self.c_cone * (nrm - EPS) - fn, 0.0)
      pd = jp.where(self.c_cone >= 1.0, pd1, z * z / (z + EPS))
      if FRIC and self.has_fric:
        # dissipation gap D = max(mu f_n, |f_t|) |v_t| + f_t . v_t  >= 0, zero iff stick or
        # sliding friction opposes the slip at the cone boundary (Coulomb).  Priced as work D dt / ell.
        d = pos(x)
        J = d._impl.efc_J
        idx = self.rows
        Jt1 = (J[idx] - J[idx + 1]) / (2 * MUB); Jt2 = (J[idx + 2] - J[idx + 3]) / (2 * MUB)
        vn = xn[nq:nq + nv]
        vt = jp.stack([Jt1 @ vn, Jt2 @ vn], 1)
        ft = f[:, 1:]
        ftn = jp.sqrt(jp.sum(ft * ft, 1) + EPS ** 2) - EPS
        a_ = self.mu_j * jp.maximum(fn, 0.0)
        m = 0.5 * (a_ + ftn + jp.sqrt((a_ - ftn) ** 2 + EPS ** 2) - EPS)
        vtn = jp.sqrt(jp.sum(vt * vt, 1) + EPSV ** 2) - EPSV
        D = jp.maximum(m * vtn + jp.sum(ft * vt, 1), 0.0)
        pd = pd + jp.where(self.mu_j > 0, D * DT / ELL, 0.0)
      return nrm, pg, pd
    def cost(x, w, xn, k, p):
      u, F = w[:nu], w[nu:]
      nrm, pg, pd = prices(x, w, xn)
      c = util.state_cost(p[0].Q, p[0].x_goal, x, qidx) + util.control_cost(p[0].R, p[0].u_ref, u)
      return c + p[1] * (jp.sum(pg) * (0.0 if NOGAP else 1.0) + jp.sum(pd) * (0.0 if NODIR else 1.0)) + REG * jp.sum(F * F)
    self.step, self.gap, self.prices, self.pos = step, gap, prices, pos
    self.sc = lambda x: float(util.state_cost(task.Q, task.x_goal, x, qidx))
    x_lb, x_ub = task.x_bounds
    u_lb, u_ub = task.u_bounds if task.u_bounds is not None else (np.full(nu, -np.inf), np.full(nu, np.inf))
    w_b = (np.concatenate([u_lb, np.full(3 * ncon, -np.inf)]), np.concatenate([u_ub, np.full(3 * ncon, np.inf)]))
    self.nlp = StagewiseNLPModel(
        N=self.N, nx=self.nx, nu=self.nw, local_cost=cost,
        terminal_cost=lambda x, p: util.state_cost(p[0].Qf, p[0].x_goal, x, qidx),
        initial_equality_constraint=lambda x, p: x - p[0].x_0,
        local_equality_constraint=lambda x, w, xn, k, p: xn - step(x, w),
        local_inequality_constraint=lambda x, w, xn, k, p: gap(xn),
        terminal_inequality_constraint=lambda x, p: jp.reshape(p[2] - util.state_cost(p[0].Q, p[0].x_goal, x, qidx), (1,)),
        x_bounds=task.x_bounds, u_bounds=w_b, gauss_newton=GN,
        params=(self.params, jp.asarray(1.0), jp.asarray(1e6)))
    def crit(p):
      # Largest price at which some force is still worth using, from the do-nothing rollout:
      # value of a unit force (pair i, step k, best direction) = |dJ/dF_ki|; its price per unit
      # = rho * (gap/ell + (c - n.d)_+).  rho_crit = max_ki value / price.
      u0 = jp.zeros(nu)
      def J(F):
        def body(x, Fk):
          w = jp.concatenate([u0, Fk])
          xn = step(x, w)
          return xn, (util.state_cost(p.Q, p.x_goal, x, qidx) + util.control_cost(p.R, p.u_ref, u0), x, xn)
        xN, (c, xs_, xn_) = jax.lax.scan(body, p.x_0, F)
        return jp.sum(c) + util.state_cost(p.Qf, p.x_goal, xN, qidx), (xs_, xn_)
      g, (xs_, xn_) = jax.grad(J, has_aux=True)(jp.zeros((self.N, 3 * ncon)))
      g = g.reshape(self.N, ncon, 3)
      val = jp.sqrt(jp.sum(g * g, -1))
      d = -g / (val[..., None] + 1e-30)
      nrm_ = jax.vmap(lambda x: pos(x)._impl.contact.frame.reshape(ncon, 3, 3)[:, 0])(xs_)
      gp = jp.maximum(jax.vmap(gap)(xn_), 0.0)
      price = gp / ELL + jp.maximum(self.c_cone[None] - jp.sum(nrm_ * d, -1), 0.0)
      return jp.max(val / (price + 1e-3)), jp.max(val)
    self.crit = jax.jit(crit)
    self.diag = jax.jit(lambda xs, ws: (
        jax.vmap(prices)(xs[:-1], ws, xs[1:]),
        jax.vmap(lambda x, w, xn: xn - step(x, w))(xs[:-1], ws, xs[1:]),
        jax.vmap(gap)(xs)))

  @staticmethod
  def _save(m):
    import tempfile
    f = tempfile.NamedTemporaryFile(suffix='.mjb', delete=False); f.close()
    mujoco.mj_saveModel(m, f.name, None)
    return f.name

  def update(self, task):
    self.task = task
    self.params = util.TranscriptionParams(
        x_0=jp.asarray(task.x_0), x_goal=jp.asarray(task.x_goal), Q=jp.asarray(task.Q), Qf=jp.asarray(task.Qf),
        u_ref=jp.asarray(task.u_ref), R=jp.asarray(task.R))
    qidx = task.quaternion_w_idxs
    self.sc = lambda x: float(util.state_cost(task.Q, task.x_goal, x, qidx))

  def solve(self, rhos=RHOS, verbose=VERB, v0=None):
    """Raise the price until the plan is exact (prices ~ 0), then polish at that price."""
    task, nlp, nu = self.task, self.nlp, self.nu
    N = self.N
    v = nlp._pack(np.tile(np.asarray(task.x_0), (N + 1, 1)), np.zeros((N, self.nw))) if v0 is None else v0
    st = dict(v=v, lam=[], zl=[], zu=[], n=0)
    hist = []; tic = time.perf_counter()

    def one(rho, iters, tag, cap=1e6):
      nlp.set_params((self.params, jp.asarray(rho), jp.asarray(float(cap))))
      prob, cb = make_problem(nlp)
      opts = dict(max_iter=iters, tol=TOL, print_level=0, sb='yes')
      if st['n'] > 0:
        opts.update(warm_start_init_point='yes', mu_init=MU_WARM,
                    warm_start_bound_push=1e-9, warm_start_bound_frac=1e-9,
                    warm_start_slack_bound_push=1e-9, warm_start_slack_bound_frac=1e-9,
                    warm_start_mult_bound_push=1e-9)
      for k_, v_ in opts.items():
        prob.add_option(k_, v_)
      st['v'], info = prob.solve(st['v'], lagrange=st['lam'], zl=st['zl'], zu=st['zu'])
      st['lam'], st['zl'], st['zu'] = info['mult_g'], info['mult_x_L'], info['mult_x_U']
      st['n'] += 1
      xs, ws = (np.asarray(q) for q in nlp._unpack(st['v']))
      (nrm, pg, pd), dyn, g = self.diag(jp.asarray(xs), jp.asarray(ws))
      nrm, pg, pd, g = (np.asarray(q) for q in (nrm, pg, pd, g))
      it = getattr(cb, 'last', {}).get('it', -1)
      xt = truem_rollout(xs[0], ws[:, :nu])
      h = dict(rho=rho, tag=tag, status=int(info['status']), it=it, goal=self.sc(xs[-1]),
               fmax=float(nrm.max()), gapw=float((pg * ELL).max()), gap_sum=float((pg * ELL).sum()),
               dirw=float(pd.max()), dir_sum=float(pd.sum()), dyn=float(np.abs(np.asarray(dyn)).max()),
               min_gap=float(g.min()), true_goal=self.sc(xt[-1]) if np.isfinite(xt).all() else float('inf'),
               t=time.perf_counter() - tic)
      # exact = less than RTOL of the total force is off the contact law (across a gap / outside the cone / non-Coulomb)
      h['fsum'] = float((nrm - EPS).sum())
      h['off'] = (h['gap_sum'] / ELL + h['dir_sum']) / max(h['fsum'], 1e-9)
      h['exact'] = bool(h['off'] < RTOL)
      hist.append(h)
      if verbose:
        print('  %-6s rho %-9.3g st %2d it %3d goal %.4f true %.4f fmax %.2e gapwork sum %.1e dir sum %.1e min_gap %.4f t %.0f' % (
            tag, rho, h['status'], it, h['goal'], h['true_goal'], h['fmax'], h['gap_sum'], h['dir_sum'], h['min_gap'], h['t']), flush=True)
      return xs, ws, h

    if SCHED == 'fixed':
      for rho in rhos:
        xs, ws, h = one(rho, ITERS, 'ladder')
        if h['exact'] and STOP:
          break
    else:
      rc, vmax = (float(q) for q in self.crit(self.params))
      self.rho_crit = rc
      if verbose:
        print('  rho_crit %.4g (max force value %.4g)' % (rc, vmax), flush=True)
      rho = rc
      for k in range(NDOWN):          # lower the price until the plan reaches the goal
        rho = rho * DOWN
        xs, ws, h = one(rho, ITERS, 'down')
        if h['goal'] < GTOL:
          break
      self.down = (xs, ws)
      # Stage B: keep the goal as a hard terminal constraint (so giving up the task is
      # infeasible) and raise the price until the plan is exact.
      cap = GCAP if (HOLD and h['goal'] < GCAP) else 1e6
      for k in range(NUP):
        if h['exact']:
          break
        rho = rho * UP
        xs, ws, h = one(rho, ITERS, 'up', cap)
    for k in range(NPOL):
      xs, ws, h = one(rho * POL_MULT, POL_ITERS, 'polish')
      if h['status'] == 0 and h['exact']:
        break
    return xs, ws, hist, sum(max(q['it'], 0) for q in hist), time.perf_counter() - tic, st['v']


if __name__ == '__main__':
  pw = None
  for seed in range(a, b):
    task = make_task(name, seed)
    if pw is None:
      pw = PW(task)
      truem = IppasLiftedMultipleShooting(task)
      truem_rollout = lambda x0, us: truem.rollout(x0, us, 0.0)[0]
    else:
      pw.update(task); truem.update(task)
    xs, ws, hist, tot, t, _ = pw.solve()
    best = min(hist, key=lambda q: q['true_goal'])
    fx = next((q for q in hist if q['exact']), None)
    row = dict(task=name, label=label, seed=seed, goal=hist[-1]['goal'], true_goal=hist[-1]['true_goal'],
               off=hist[-1]['off'], exact=hist[-1]['exact'], gap_sum=hist[-1]['gap_sum'], dir_sum=hist[-1]['dir_sum'], nsolve=len(hist), last_status=hist[-1]['status'],
               ok=hist[-1]['goal'] < 0.01, true_ok=hist[-1]['true_goal'] < 0.01,
               best_true_goal=best['true_goal'], best_rho=best['rho'],
               first_exact_rho=fx and fx['rho'], first_exact_goal=fx and fx['goal'], first_exact_true=fx and fx['true_goal'], gapw=hist[-1]['gapw'], dirw=hist[-1]['dirw'],
               fmax=hist[-1]['fmax'], min_gap=hist[-1]['min_gap'], it=tot, time=t, hist=hist,
               cfg=dict(hold=HOLD, gcap=GCAP, rtol=RTOL, sched=SCHED, down=DOWN, up=UP, gtol=GTOL, rho_crit=getattr(pw, 'rho_crit', None), fric=FRIC, epsv=EPSV, stop=STOP, npol=NPOL, pol_iters=POL_ITERS, pol_mult=POL_MULT, xtol=XTOL, rhos=RHOS, ell=ELL, eps=EPS, reg=REG, iters=ITERS, tol=TOL, gn=GN, nodir=NODIR, nogap=NOGAP))
    print(json.dumps({k: v_ for k, v_ in row.items() if k not in ('hist', 'cfg')}), flush=True)
    sd = os.environ.get('SAVE_DIR')
    if sd:
      os.makedirs(sd, exist_ok=True)
      np.savez(f'{sd}/{label}_{name}_{seed}.npz', xs=xs, ws=ws)
      if getattr(pw, 'down', None) is not None:
        np.savez(f'{sd}/{label}D_{name}_{seed}.npz', xs=pw.down[0], ws=pw.down[1])
    with open(out, 'a') as f:
      f.write(json.dumps(row) + '\n')
