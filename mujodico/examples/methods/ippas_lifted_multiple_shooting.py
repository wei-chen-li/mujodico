"""IP-PAS (jitted FATROP interior point + parallel associative scan) method."""

import hashlib
import os
import time

import jax

jax.config.update('jax_enable_x64', True)

# Persistent XLA compilation cache: later processes skip most of the compile
# (AllegroBall cold start 63 s -> 19 s).  Respects an existing JAX cache
# setting; set IPPAS_JAX_CACHE='' to disable or to a path to relocate.
_CACHE = os.environ.get('IPPAS_JAX_CACHE',
                        os.path.expanduser('~/.cache/mujodico_ippas'))
if _CACHE and not jax.config.jax_compilation_cache_dir:
  jax.config.update('jax_compilation_cache_dir', _CACHE)
  jax.config.update('jax_persistent_cache_min_compile_time_secs', 1.0)

import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402

from mujodico import trajopt  # noqa: E402
from mujodico.examples import methods  # noqa: E402
from mujodico.examples.methods import util  # noqa: E402
from mujodico.examples.tasks import Task  # noqa: E402
from mujodico.trajopt._src.fatrop_ref import ippas  # noqa: E402
from mujodico.trajopt._src import transcriptions as _trx_mod  # noqa: E402


_SRC_HASH = []


def _source_hash():
  """Hash of the package sources that the traced solve depends on."""
  if not _SRC_HASH:
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    h = hashlib.sha256()
    for sub in ('trajopt', 'mjx', 'examples/methods', 'examples/tasks'):
      for dp, dn, fs in sorted(os.walk(os.path.join(root, sub))):
        dn.sort()
        for f in sorted(fs):
          if f.endswith('.py'):
            fp = os.path.join(dp, f)
            h.update(fp[len(root):].encode())
            with open(fp, 'rb') as fh:
              h.update(fh.read())
    _SRC_HASH.append(h.hexdigest())
  return _SRC_HASH[0]


def _fp(h, v):
  """Feed a nested config value into hash ``h`` deterministically."""
  if isinstance(v, dict):
    h.update(b'{')
    for k in sorted(v, key=str):
      h.update(str(k).encode()); _fp(h, v[k])
    h.update(b'}')
  elif isinstance(v, (list, tuple)):
    h.update(b'[')
    for q in v:
      _fp(h, q)
    h.update(b']')
  elif isinstance(v, (np.ndarray, jax.Array)):
    a = np.asarray(v)
    h.update(f'{a.dtype}{a.shape}'.encode()); h.update(a.tobytes())
  else:
    h.update(repr(v).encode())


def _sd_box_pts(p, h):
  """Exact signed distance of points p (..., 3), in the box frame, to a box of half sizes h."""
  q = jp.abs(p) - h
  return jp.sqrt(jp.sum(jp.maximum(q, 0.0) ** 2, -1) + 1e-12) + jp.minimum(jp.max(q, -1), 0.0)


def _sd_cyl_pts(p, rad, hh):
  """Exact signed distance of points p (..., 3), in the cylinder frame (axis z), to a cylinder."""
  dr = jp.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - rad
  dz = jp.abs(p[..., 2]) - hh
  out = jp.sqrt(jp.maximum(dr, 0.0) ** 2 + jp.maximum(dz, 0.0) ** 2 + 1e-12)
  return out + jp.minimum(jp.maximum(dr, dz), 0.0)


def clearance_fn(mjmodel, spec):
  """Signed distances (>= 0 when clear) between non-colliding link boxes and
  object geoms, from the configuration only.  No contact pairs are added and
  no geometry is inflated: this keeps visual-only links out of the object.

  ``spec`` = dict(boxes=[geom ids], spheres=[geom ids], cylinders=[geom ids]).
  Box-sphere signed distance is exact: with ``p`` the sphere centre in the box
  frame and ``q = |p| - h``, sd = ||max(q, 0)|| + min(max_i q_i, 0) - r.
  Box-cylinder (one value per pair): min of the exact point-cylinder distance
  over a grid on the box surface (``cyl_grid`` per axis, default 9) and the
  exact point-box distance over points on the cylinder's two rims
  (``cyl_rim``, default 96).  Faces, corners and box edges against the
  cylinder side are within ~0.5 mm; edge-on-rim crossings within ~1 mm."""
  from mujodico import mjx
  m = mjx.put_model(mjmodel)
  d0 = mjx.make_data(m)
  boxes = np.asarray(spec['boxes'], int)
  spheres = np.asarray(spec.get('spheres', ()), int)
  cyls = np.asarray(spec.get('cylinders', ()), int)
  h = jp.asarray(mjmodel.geom_size[boxes])
  r = jp.asarray(mjmodel.geom_size[spheres, 0]) if spheres.size else None
  nq = mjmodel.nq
  if cyls.size:
    n = int(spec.get('cyl_grid', 9)); g = np.linspace(-1.0, 1.0, n)
    G = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    G = G[np.abs(G).max(1) > 1 - 1e-9]                       # surface points of the unit cube
    box_pts = jp.asarray(G)[None] * h[:, None, :]            # (nb, P, 3) in each box frame
    nr = int(spec.get('cyl_rim', 96)); th = np.linspace(0, 2 * np.pi, nr, endpoint=False)
    rim = []
    for c in cyls:
      rad, hh = mjmodel.geom_size[c, 0], mjmodel.geom_size[c, 1]
      ring = np.stack([rad * np.cos(th), rad * np.sin(th), np.zeros(nr)], -1)
      rim.append(np.concatenate([ring + [0, 0, hh], ring - [0, 0, hh]]))
    rim = jp.asarray(np.stack(rim))                          # (nc, 2nr, 3) in each cylinder frame
    csz = jp.asarray(mjmodel.geom_size[cyls, :2])

  def fn(x):
    d = mjx.kinematics(m, d0.replace(qpos=x[:nq]))
    bp, bR = d.geom_xpos[boxes], d.geom_xmat[boxes]
    out = []
    for j in range(spheres.size):
      c = d.geom_xpos[spheres[j]]
      p = jp.einsum('bji,bj->bi', bR, c[None] - bp)
      out.append(_sd_box_pts(p, h) - r[j])
    if cyls.size:
      # The min over sample points is evaluated without derivatives; only the
      # minimizing point is differentiated (same derivatives as the min, a.e.,
      # at a tiny fraction of the memory of a Hessian through all points).
      sg = jax.lax.stop_gradient
      nb = boxes.size; ib = jp.arange(nb)
      for j in range(cyls.size):
        cp, cR = d.geom_xpos[cyls[j]], d.geom_xmat[cyls[j]]
        wpts = sg(bp)[:, None, :] + jp.einsum('bij,bpj->bpi', sg(bR), box_pts)
        k1 = jp.argmin(_sd_cyl_pts(jp.einsum('ji,bpj->bpi', sg(cR), wpts - sg(cp)), csz[j, 0], csz[j, 1]), -1)
        p1 = bp + jp.einsum('bij,bj->bi', bR, box_pts[ib, k1])                  # (nb, 3) world
        s1 = _sd_cyl_pts((p1 - cp) @ cR, csz[j, 0], csz[j, 1])
        rw0 = sg(cp) + rim[j] @ sg(cR).T
        k2 = jp.argmin(_sd_box_pts(jp.einsum('bji,bpj->bpi', sg(bR), rw0[None] - sg(bp)[:, None, :]), h[:, None, :]), -1)
        rw = cp + rim[j][k2] @ cR.T                                              # (nb, 3) world
        s2 = _sd_box_pts(jp.einsum('bji,bj->bi', bR, rw - bp), h)
        out.append(jp.minimum(s1, s2))
    return jp.concatenate(out)
  return fn


def _float32(fn):
  """Run ``fn`` in float32 (inputs cast down, output cast back to float64)."""
  def wrapped(*args):
    args32 = [None if a is None else jp.asarray(a).astype(jp.float32)
              for a in args]
    with jax.enable_x64(False):
      out = fn(*args32)
    return out.astype(jp.float64)
  return wrapped


def _with_contact_tol(task, tol):
  import copy
  t = copy.copy(task)
  model = copy.deepcopy(task.model)
  model.opt.tolerance = tol
  object.__setattr__(t, 'model', model)
  return t


class IppasLiftedMultipleShooting:
  """Lifted multiple shooting solved by IP-PAS.

  The whole interior-point solve runs on the device as one compiled program.
  It is compiled once per task class; ``update(task)`` swaps the runtime
  parameters (initial state, goal, weights) without recompiling.

  Args:
    task: the task.
    gauss_newton: use the objective Hessian only (``'cost'``), as in the
      paper; otherwise the exact Lagrangian Hessian (expensive for MJX).
    smoothing_scale: contact smoothing relative to ``task.contact_smoothing``.
      The other lifted-multiple-shooting methods use ``0.001``.
    linear_backend: ``'pas'`` (parallel associative scan) or ``'serial'``.
    max_iter: compiled iteration cap (``solve(iterations=...)`` may be lower).
    sap_warmstart: start MJX's contact solve in the contact equality from
      the trajectory's next-state velocity.  Only consistent when combined
      with a tight ``contact_solver_tol`` (the solution then no longer
      depends on the start): warm + 1e-8 costs about the same as the default
      cold 1e-5 solve while being ~1000x more accurate.
    contact_solver_tol: override ``model.opt.tolerance`` for planning.
    mjx_float32: evaluate the MJX dynamics and contact solve (and their
      Jacobians) in float32; the interior-point method stays float64.
      ``'deriv'``: constraint values stay float64, only the Jacobians and
      curvature use float32 (they only shape the search direction).
    state_bounds: impose the joint-range state bounds of ``task.x_bounds``.
      Off by default: before the ``jnt_type`` fix in ``Task.x_bounds`` these
      were silently empty, which is the setting the paper's Table II was
      produced with, and enabling them lowers success (PushBox2d 100% -> 85%).
    far_field_margin: Hunt-Crossley far field depends on position only
      beyond this distance (velocity terms faded out over ``[0, margin]``);
      ``None`` keeps the legacy law, whose far field grows with approach
      speed (the source of "ghost" contacts on PushSquareKnob).
    hessian_rows: with ``gauss_newton=False``, which constraint rows
      contribute curvature: ``'all'``, ``'dynamics'`` or ``'equality'``.
    velocity_bound: if given, impose ``|qvel| <= velocity_bound`` (scalar or
      per-dof array) as state bounds; keeps iterates in the regime where the
      time-stepping contact law is meaningful.
    smoothing_schedule: outer continuation, a sequence of
      ``(smoothing multiplier, iterations)``; each phase warm-starts the
      primal from the previous one.  The smoothing is a runtime parameter, so
      phases share one compiled program.
    cf_init: ``'zero'`` or ``'physics'`` (lifted forces initialized from the
      contact law along the initial guess).
    options: overrides for :class:`ippas.IpPasOptions` fields.
  """

  def __new__(cls, task: Task, *args, **kwargs):
    if task.contact_smoothing is None and not args and not kwargs:
      from mujodico.examples.methods.ippas_native_lifted_multiple_shooting import IppasLiftedMultipleShooting as NativeMethod
      return NativeMethod(task)
    return super().__new__(cls)

  def __init__(
      self,
      task: Task,
      *,
      gauss_newton: bool = True,
      smoothing_scale: float = 0.01,
      linear_backend: str = 'pas',
      max_iter: int = 500,
      state_bounds: bool = False,
      condense_contact: bool = True,
      sap_warmstart: bool = False,
      contact_solver_tol: float | None = None,
      mjx_float32: bool = False,
      far_field_margin: float | None = None,
      hessian_rows: str = 'all',
      velocity_bound=None,
      smoothing_schedule=None,
      cf_init: str = 'zero',
      best_tol=None,
      match_lookahead: bool = False,
      starts=None,
      inner_verify=None,
      dyn_curvature: str = 'full',
      cf_shift: float = 0.0,
      **options,
  ):
    _init_cfg = {k: v for k, v in locals().items()
                 if k not in ('self', 'task', '__class__')}
    self.state_bounds = state_bounds
    self.far_field_margin = far_field_margin
    # Tie the Hunt-Crossley smoothing lookahead to the smoothing level, so a
    # phase with smoothing -> 0 approaches the unsmoothed (true) law instead
    # of a 2*dt-lookahead model.  Unchanged law at smoothing multiplier 1.
    self.match_lookahead = match_lookahead
    # Multi-start discovery: each entry overrides keys of the first phase
    # (e.g. [{'mu_init': 0.1}, {'mu_init': 1e-3}]); the whole schedule runs
    # per start and the result with the lowest planning objective is kept.
    self.starts = None if starts is None else [dict(q) for q in starts]
    # In-loop verified stop: dict(Q=weights, tol=..., every=5, phases='accept'
    # or 'all').  Every `every` iterations, if the plan's own end state is
    # within tol of the goal, roll the controls out under the full true law
    # (unsmoothed) from x0; when that end state is within tol too, the phase
    # stops there and its iterate is accepted (status 'user_stop').
    self.inner_verify = None if inner_verify is None else dict(inner_verify)
    self.dyn_curvature = dyn_curvature
    # Barrier shift on the lifted contact forces: cf >= -cf_shift (and the
    # elliptic cone shifted along the normal).  The consistency equality
    # still forces cf = Phi >= 0 at a solution; the shift only bounds the
    # barrier's push (mu / slack) on released contacts, whose lifted force
    # sits on the smoothing tail (~eps / gap) and would otherwise be pushed
    # back toward contact.  0 = original formulation.
    self.cf_shift = float(cf_shift)
    _ref = (task.contact_smoothing * smoothing_scale if match_lookahead
            else None)
    self._lookahead_ref = _ref
    self.hessian_rows = hessian_rows
    self.velocity_bound = velocity_bound
    # Phases: dicts with keys smoothing, iters, mu_min, mu_init, hess
    # (curvature weights of dynamics/equality/inequality rows), or tuples
    # (smoothing, iters[, mu_min[, mu_init]]).
    self.smoothing_schedule = (None if smoothing_schedule is None else
                               list(smoothing_schedule))
    self.cf_init = cf_init
    # Return the lowest-objective iterate (over all phases) whose constraint
    # violation, contact consistency included, is below best_tol.
    self.best_tol = best_tol
    self._runtime_smoothing = smoothing_schedule is not None
    self.condense_contact = condense_contact
    self._nu = task.nu
    self.sap_warmstart = sap_warmstart
    if contact_solver_tol is not None:
      # Planning model with a tighter contact-solver tolerance (MJX's SAP
      # stops on the Newton velocity step; the default 1e-5 leaves force
      # errors ~1e-3 on these tasks).
      task = _with_contact_tol(task, contact_solver_tol)
    self.mjx_float32 = mjx_float32
    self._build_task = task
    self.transcription = methods.LiftedMultipleShootingTranscription(
        task, contact_smoothing=task.contact_smoothing * smoothing_scale,
        sap_warmstart=sap_warmstart, far_field_margin=far_field_margin,
        lookahead_ref=_ref)
    self.hessian_mode = 'cost' if gauss_newton else 'exact_lagrangian'
    # Tuned defaults for the contact benchmarks (see benchmark_ippas.py):
    # FATROP's algorithm unchanged except watchdog off (as in the paper's
    # runs) and a barrier-parameter floor of 1e-2, which was the best or tied
    # best setting on every Table II task.  Pass mu_min=0.0 and
    # watchdog_shortened_iter_trigger=10 for stock FATROP behavior.
    opts = dict(max_iter=max_iter, record_trace=False,
                watchdog_shortened_iter_trigger=0, mu_min=1e-2)
    opts.update(options)
    self.options = ippas.IpPasOptions(**opts)
    self.linear_backend = linear_backend
    self.solver = self._make_solver()
    # Persist the traced solve across processes (skips ~10 s of tracing per
    # horizon).  IPPAS_EXPORT='' disables; any code change invalidates it.
    exp_dir = os.environ.get('IPPAS_EXPORT', os.path.join(_CACHE, 'export')
                             if _CACHE else '')
    if exp_dir:
      self.solver.export_dir = exp_dir
      self.solver.export_key = self._fingerprint(_init_cfg)
    self._task = task

  def _make_solver(self) -> ippas.IpPasSolver:
    trans = self.transcription
    x_lb, x_ub = trans.x_bounds
    if not self.state_bounds:
      x_lb = np.full_like(x_lb, -np.inf)
      x_ub = np.full_like(x_ub, np.inf)
    if self.velocity_bound is not None:
      nq, nv = self._build_task.model.nq, self._build_task.model.nv
      vb = np.broadcast_to(np.asarray(self.velocity_bound, float), (nv,))
      x_lb, x_ub = np.array(x_lb, float), np.array(x_ub, float)
      x_lb[nq:nq + nv] = np.maximum(x_lb[nq:nq + nv], -vb)
      x_ub[nq:nq + nv] = np.minimum(x_ub[nq:nq + nv], vb)
    w_lb, w_ub = trans.w_bounds
    # Rows of finite lower bounds on lifted forces (shifted by cf_shift).
    cf_rows = np.isfinite(w_lb)
    cf_rows[:self._nu] = False
    use_shift = self._use_cf_shift()
    static_shift = self.cf_shift
    x_lb_idx = np.flatnonzero(np.isfinite(x_lb))
    x_ub_idx = np.flatnonzero(np.isfinite(x_ub))
    w_lb_idx = np.flatnonzero(np.isfinite(w_lb))
    w_ub_idx = np.flatnonzero(np.isfinite(w_ub))
    n_soc = jax.eval_shape(trans.stage_inequality, jp.zeros(trans.nx),
                           jp.zeros(trans.nw)).size
    # Optional link-object clearance (task attribute ``clearance_spec``).
    cspec = getattr(self._build_task, 'clearance_spec', None)
    clear = (clearance_fn(self._build_task.model, cspec) if cspec else None)
    self._clear_x0 = jax.jit(clear) if clear is not None else None
    n_clear = (jax.eval_shape(clear, jp.zeros(trans.nx)).size if clear
               else 0)
    # Optional virtual-wrench homotopy (task attribute ``virtual_spec``,
    # contact-invariant style): extra actuators push the object directly;
    # their use costs virt_w * |u_v / scale|^2 * (1 + (d_a^2 + d_b^2) / delta^2),
    # d_a, d_b = distance of finger group a / b to the object, so using them
    # pulls both fingers onto the object.  virt_w is a per-phase parameter
    # (phase key 'virt_w'), annealed up until real contacts carry the load.
    vspec = getattr(self._build_task, 'virtual_spec', None)
    if vspec:
      fa, fb = list(vspec['fingers_a']), list(vspec['fingers_b'])
      prox = clearance_fn(self._build_task.model,
                          dict(boxes=[vspec['object']], spheres=fa + fb))
      v_idx = jp.asarray(vspec['u_idx'], int)
      v_sc = jp.asarray(vspec.get('scale', np.ones(len(vspec['u_idx']))), jp.float64)
      v_del = float(vspec.get('delta', 0.01))
      def vcost(x, w, p):
        uv = w[v_idx] / v_sc
        dd = jp.maximum(prox(x), 0.0)
        da, db = jp.min(dd[:len(fa)]), jp.min(dd[len(fa):])
        return p['virt_w'] * jp.sum(uv * uv) * (1.0 + (da * da + db * db) / v_del ** 2)
    else:
      vcost = lambda x, w, p: 0.0
    dynamics, stage_equality = trans.dynamics, trans.stage_equality
    deriv = {}
    if self.mjx_float32:
      t = self._build_task
      with jax.enable_x64(False):
        d32, e32, _, _ = trajopt.lifted_shooting_transcription(
            mjmodel=t.model, contact_approximation=t.contact_approx,
            contact_smoothing=trans.contact_smoothing, u_bounds=t.u_bounds,
            sap_warmstart=self.sap_warmstart,
            far_field_margin=self.far_field_margin,
            lookahead_ref=self._lookahead_ref)
      if self.mjx_float32 == 'deriv':   # values float64, derivatives float32
        deriv = dict(deriv_dynamics=_float32(d32),
                     deriv_stage_equality=_float32(e32))
      else:
        dynamics, stage_equality = _float32(d32), _float32(e32)

    # FATROP has no simple bounds: every bound is a slack-backed path
    # inequality ``g(x, w) >= 0``.
    def stage_inequality(x, w, prm=None):
      prm = prm or {}
      if use_shift:
        sh = prm.get('cf_shift', static_shift)
        ws = w + sh * jp.asarray(cf_rows, w.dtype)
      else:
        ws = w
      values = [
          x[x_lb_idx] - x_lb[x_lb_idx],
          x_ub[x_ub_idx] - x[x_ub_idx],
          ws[w_lb_idx] - w_lb[w_lb_idx],
          w_ub[w_ub_idx] - w[w_ub_idx],
          trans.stage_inequality(x, ws),
      ]
      if clear is not None:
        # relaxed only by whatever the (fixed) initial state already violates
        values.append(clear(x) - prm.get('clear_lb', 0.0))
      return jp.concatenate(values)

    n_ineq = (x_lb_idx.size + x_ub_idx.size + w_lb_idx.size + w_ub_idx.size +
              n_soc + n_clear)

    # The solver has stage inequalities only (x_0..x_{N-1}); the terminal
    # state gets the clearance as a one-sided quadratic penalty.
    rho = float((cspec or {}).get('terminal_weight', 1e5))
    def terminal_cost(x, p):
      c = trans.terminal_cost(x, p['p'])
      if clear is not None:
        v = jp.minimum(clear(x) - p.get('ineq', {}).get('clear_lb', 0.0), 0.0)
        c = c + rho * jp.sum(v * v)
      return c
    return ippas.IpPasSolver(
        horizon=trans.N,
        nx=trans.nx,
        nw=trans.nw,
        stage_cost=lambda x, w, p: trans.stage_cost(x, w, p['p']) + vcost(x, w, p),
        terminal_cost=terminal_cost,
        dynamics=dynamics,
        stage_equality=stage_equality,
        stage_inequality=stage_inequality,
        ineq_lb=np.zeros(n_ineq),
        ineq_ub=np.full(n_ineq, np.inf),
        hessian_mode=self.hessian_mode,
        linear_backend=self.linear_backend,
        options=self.options,
        # cf - f_contact(x, u) = 0 has an identity block in the cf columns:
        # condense the lifted forces out of the KKT solves (exact).
        eq_identity_cols=(np.arange(self._nu, trans.nw)
                          if self.condense_contact else None),
        check_state=np.asarray(trans.params.x_0),
        equality_takes_next=self.sap_warmstart,
        equality_param=('contact_smoothing' if self._runtime_smoothing
                        else None),
        ineq_param=('ineq' if (use_shift and self._runtime_smoothing)
                    or clear is not None else None),
        hessian_rows=self.hessian_rows,
        stop_fn=self._make_stop_fn(),
        stop_every=(self.inner_verify or {}).get('every', 5),
        dyn_curvature=self.dyn_curvature,
        **deriv,
    )

  def _make_stop_fn(self):
    iv = self.inner_verify
    if iv is None:
      return None
    trans = self.transcription
    true_step = trans.true_step
    if true_step is None:
      raise ValueError('inner_verify needs a transcription with true_step')
    nu = self._nu
    qidx = self._build_task.quaternion_w_idxs
    Qm = jp.asarray(np.asarray(iv['Q'], np.float64))

    def stop_fn(x, w, prm):
      goal = prm['p'].x_goal
      tol = prm['stop_tol']   # runtime: changing it does not retrace
      plan = util.state_cost(Qm, goal, x[-1], qidx)

      def roll(_):
        def step(xk, u):
          return true_step(xk, u, jp.asarray(0.0))[0], None
        xN, _ = jax.lax.scan(step, prm['x0'], w[:, :nu])
        c = util.state_cost(Qm, goal, xN, qidx)
        return jp.isfinite(c) & (c <= tol)
      return jax.lax.cond(plan <= tol, roll, lambda _: jp.asarray(False), None)
    return stop_fn

  def _fingerprint(self, cfg):
    """Hash of everything the traced solve closes over: package source,
    planning model, task-structure arrays and constructor settings."""
    import mujoco
    t = self._build_task
    h = hashlib.sha256(_source_hash().encode())
    m = t.model
    buf = np.empty(mujoco.mj_sizeModel(m), np.uint8)
    mujoco.mj_saveModel(m, None, buf)
    h.update(buf.tobytes())
    _fp(h, dict(cls=type(t).__name__, horizon=t.horizon, nx=t.nx, nu=t.nu,
                contact_approx=t.contact_approx,
                contact_smoothing=t.contact_smoothing, u_bounds=t.u_bounds,
                x_bounds=t.x_bounds,
                quat=list(t.quaternion_w_idxs),
                clearance=getattr(t, 'clearance_spec', None),
                virtual=getattr(t, 'virtual_spec', None),
                lin_batch=os.environ.get('IPPAS_LIN_BATCH'),
                # host-side settings do not change the traced program
                cfg={k: v for k, v in cfg.items()
                     if k not in ('smoothing_schedule', 'starts')},
                iv={k: v for k, v in (self.inner_verify or {}).items()
                    if k not in ('phases', 'tol')},
                runtime_smoothing=self._runtime_smoothing,
                face_ff=repr(_trx_mod.FACE_FF)))
    return h.hexdigest()

  def update(self, task: Task):
    self.transcription.update(task)
    self._task = task

  # rollout() applies every constraint force of the SAP solve (joint limits
  # included), i.e. MuJoCo's law; False reproduces the contact-only rollout.
  full_law_rollout = True

  _PHASE_KEYS = ('smoothing', 'iters', 'mu_min', 'mu_init', 'hess')

  def _use_cf_shift(self):
    sched = [self._phase(q) for q in (self.smoothing_schedule or [])]
    return self.cf_shift > 0 or any(q.get('cf_shift', 0) > 0 for q in sched)

  @classmethod
  def _phase(cls, ph):
    """Phase as a dict; tuples are (smoothing, iters[, mu_min[, mu_init]])."""
    return dict(ph) if isinstance(ph, dict) else dict(zip(cls._PHASE_KEYS, ph))

  def _params(self, phase=None):
    p = self.transcription.params
    out = {'x0': jp.asarray(p.x_0), 'p': p}
    if self.inner_verify is not None:
      ph = self._phase(phase or {})
      on = ph.get('stop', bool(ph.get('accept')) or
                  self.inner_verify.get('phases', 'accept') == 'all')
      out['stop_on'] = jp.asarray(1.0 if on else 0.0, jp.float64)
      out['stop_tol'] = jp.asarray(float(self.inner_verify['tol']), jp.float64)
    if self.best_tol is not None:
      out['best_tol'] = jp.asarray(self.best_tol, jp.float64)
    if self._runtime_smoothing:
      ph = self._phase(phase or {'smoothing': 1.0})
      sched = [self._phase(q) for q in self.smoothing_schedule]
      out['contact_smoothing'] = jp.asarray(
          self.transcription.contact_smoothing * ph.get('smoothing', 1.0))
      # Keep the params structure identical across phases (one compile).
      if any('mu_min' in q for q in sched):
        out['mu_min'] = jp.asarray(ph.get('mu_min', self.options.mu_min),
                                   jp.float64)
      if any('mu_init' in q for q in sched):
        out['mu_init'] = jp.asarray(ph.get('mu_init', self.options.mu_init),
                                    jp.float64)
      if self._use_cf_shift():
        # Phase key 'cf_shift' (default: the constructor's cf_shift).
        out.setdefault('ineq', {})['cf_shift'] = jp.asarray(
            ph.get('cf_shift', self.cf_shift), jp.float64)
      if any('hess' in q for q in sched):
        if self.hessian_mode != 'exact_lagrangian':
          raise ValueError("phase 'hess' weights need gauss_newton=False")
        out['hessian_weights'] = jp.asarray(ph.get('hess', (1.0, 1.0, 1.0)),
                                            jp.float64)
    vspec = getattr(self._build_task, 'virtual_spec', None)
    if vspec:
      out['virt_w'] = jp.asarray(float(self._phase(phase or {}).get(
          'virt_w', vspec.get('weight', 1.0))), jp.float64)
    if getattr(self, '_clear_x0', None) is not None:
      c0 = np.asarray(self._clear_x0(jp.asarray(p.x_0)))
      # Phase key 'clear_slack' (default 0) loosens every clearance bound by
      # that much: a collision homotopy (e.g. let pads pass through a table
      # during discovery, then enforce clearance in the polish phases).
      slack = float(self._phase(phase or {}).get('clear_slack', 0.0))
      out.setdefault('ineq', {})['clear_lb'] = jp.asarray(
          np.minimum(c0, 0.0) - 1e-4 * (c0 < 0) - slack, jp.float64)
    return out

  def physics_forces(self, xs, us, smoothing_mult: float = 1.0):
    """Contact forces of the contact law along ``(xs, us)`` (lifted-force
    initialization)."""
    trans = self.transcription
    nu = us.shape[-1]
    ncf = trans.nw - nu
    if getattr(self, '_physics_forces', None) is None:
      def f(x, u, eps):
        w = jp.concatenate([u, jp.zeros(ncf)])
        return -trans.stage_equality(x, w, None, eps)
      self._physics_forces = jax.jit(jax.vmap(f, in_axes=(0, 0, None)))
    eps = jp.asarray(trans.contact_smoothing * smoothing_mult)
    return np.asarray(self._physics_forces(jp.asarray(xs[:-1]),
                                           jp.asarray(us), eps))

  def rollout(self, x0, us, smoothing_mult: float = 1.0):
    """Simulate the contact law from ``x0`` under ``us``: a trajectory that
    is consistent by construction. Returns ``(xs, cfs)``."""
    trans = self.transcription
    nu = us.shape[-1]
    ncf = trans.nw - nu
    if getattr(self, '_rollout', None) is None:
      full = getattr(trans, 'true_step', None) if self.full_law_rollout else None
      def f(x0_, us_, eps):
        def step(x, u):
          if full is not None:   # all constraint forces (incl. joint limits)
            xn, cf = full(x, u, eps)
            return xn, (xn, cf)
          cf = -trans.stage_equality(x, jp.concatenate([u, jp.zeros(ncf)]),
                                     None, eps)
          xn = trans.dynamics(x, jp.concatenate([u, cf]))
          return xn, (xn, cf)
        _, (xs_, cfs_) = jax.lax.scan(step, x0_, us_)
        return jp.concatenate([x0_[None], xs_]), cfs_
      self._rollout = jax.jit(f)
    eps = jp.asarray(trans.contact_smoothing * smoothing_mult)
    xs, cfs = self._rollout(jp.asarray(x0), jp.asarray(us), eps)
    return np.asarray(xs), np.asarray(cfs)

  def objective(self, xs, ws):
    """Planning objective of a trajectory (stage costs + terminal cost)."""
    if getattr(self, '_objective', None) is None:
      sv = self.solver
      def f(xs_, ws_, params):
        c = jax.vmap(sv.stage_cost, in_axes=(0, 0, None))(xs_[:-1], ws_, params)
        return jp.sum(c) + sv.terminal_cost(xs_[-1], params)
      self._objective = jax.jit(f)
    return float(self._objective(jp.asarray(xs), jp.asarray(ws),
                                 self._params(None)))

  def _start_init(self, st, traj_init):
    """Apply a start's initial-guess overrides (u_noise, u_rand); returns
    (phase overrides, initial guess)."""
    st = dict(st)
    noise = st.pop('u_noise', None)   # (scale, seed): perturb the initial controls
    ti = traj_init
    if noise is not None:
      sc, sd = noise
      us0 = np.asarray(traj_init['us'], dtype=np.float64)
      ti = dict(traj_init)
      ti['us'] = us0 + sc * np.random.default_rng(int(sd)).standard_normal(us0.shape)
    rnd = st.pop('u_rand', None)   # (blocks, seed): piecewise-constant random
    if rnd is not None:            # controls over the control range, rolled out
      nb, sd = rnd
      us0 = np.asarray(traj_init['us'], dtype=np.float64)
      m = self._build_task.model
      lo = np.where(m.actuator_ctrllimited, m.actuator_ctrlrange[:, 0], -1.0)
      hi = np.where(m.actuator_ctrllimited, m.actuator_ctrlrange[:, 1], 1.0)
      g = np.random.default_rng(int(sd))
      blk = g.uniform(lo, hi, (int(nb), us0.shape[1]))
      us = blk[np.minimum(np.arange(us0.shape[0]) * int(nb) // us0.shape[0],
                          int(nb) - 1)]
      xr, _ = self.rollout(np.asarray(traj_init['xs'])[0], us, 0.0)
      ti = dict(traj_init, xs=np.asarray(xr), us=us)
    return st, ti

  def _solve_batch(self, traj_init: dict):
    """All starts at once: the jitted IP-PAS solve vmapped over starts.
    Parameter leaves that agree across starts stay unbatched (their
    lax.cond branches stay real branches).  Same per-start logic as
    _solve_one (best_tol tracking, accept phases), minus early exit."""
    trans = self.transcription
    base = list(self.smoothing_schedule)
    sts, tis = zip(*[self._start_init(s, traj_init) for s in self.starts])
    B = len(sts); nu = np.asarray(traj_init['us']).shape[-1]
    x = np.stack([np.asarray(t['xs'], np.float64) for t in tis])
    w = np.stack([np.concatenate([np.asarray(t['us'], np.float64),
                                  np.zeros((trans.N, trans.nw - nu))], 1)
                  for t in tis])
    if not hasattr(self, '_vsolve'):
      self._vsolve = {}
    best = [(np.inf, None, None)] * B
    accepted = [None] * B
    its = np.zeros(B, int); resto = np.zeros(B, int)
    phases = [[] for _ in range(B)]
    for i_ph, phase in enumerate(base):
      ps = []
      for st in sts:
        ph = self._phase(phase)
        if i_ph == 0:
          ph.update(st)
        ps.append(self._params(ph))
      leaves = [jax.tree.leaves(p) for p in ps]
      treedef = jax.tree.structure(ps[0])
      batched = [not all(np.array_equal(np.asarray(l[k]), np.asarray(leaves[0][k]))
                         for l in leaves) for k in range(len(leaves[0]))]
      params = jax.tree.unflatten(treedef, [
          jp.stack([l[k] for l in leaves]) if b else leaves[0][k]
          for k, b in enumerate(batched)])
      in_ax = jax.tree.unflatten(treedef, [0 if b else None for b in batched])
      n_it = min(int(self._phase(phase)['iters']), self.options.max_iter)
      key = (tuple(batched), B)
      fn = self._vsolve.get(key)
      args = (params, jp.asarray(x), jp.asarray(w), jp.asarray(n_it))
      if fn is None:
        f = jax.jit(jax.vmap(self.solver._solve_impl, in_axes=(in_ax, 0, 0, None)))
        low = f.lower(*args)
        opts = ippas.compile_options()
        fn = low.compile(compiler_options=opts) if opts else low.compile()
        self._vsolve[key] = fn
      S = fn(*args)
      x = np.asarray(S.cur.x); w = np.asarray(S.cur.w)
      it_b = np.asarray(S.it); its += it_b; resto += np.asarray(S.n_resto)
      st_b = np.asarray(S.status); bo = np.asarray(S.best_obj)
      bx = np.asarray(S.best_x); bw = np.asarray(S.best_w)
      ph0 = self._phase(phase)
      track = ph0.get('track_best', phase is base[-1])
      for b in range(B):
        phases[b].append(dict(phase=ph0, iterations=int(it_b[b]),
                              status=ippas.STATUS_NAMES.get(int(st_b[b]), str(int(st_b[b])))))
        if self.best_tol is not None and track and float(bo[b]) < best[b][0]:
          best[b] = (float(bo[b]), bx[b], bw[b])
        if ph0.get('accept'):
          sm = ph0.get('smoothing', 1.0)
          if self.best_tol is not None and np.isfinite(float(bo[b])):
            accepted[b] = (bx[b], bw[b], i_ph, sm, True)
          elif accepted[b] is None:
            accepted[b] = (x[b], w[b], i_ph, sm, False)
    out = []
    last_sm = self._phase(base[-1]).get('smoothing', 1.0)
    for b in range(B):
      xb, wb, ret, sm = x[b], w[b], 'last', last_sm
      if best[b][1] is not None:
        xb, wb, ret = best[b][1], best[b][2], 'best'
      if accepted[b] is not None:
        a = accepted[b]
        xb, wb, sm = a[0], a[1], a[3]
        ret = ('accepted%d' if a[4] else 'fallback%d') % a[2]
      out.append(({'xs': xb, 'us': wb[:, :nu], 'cfs': wb[:, nu:],
                   'status': phases[b][-1]['status'], 'iterations': int(its[b]),
                   'restorations': int(resto[b])}, ret, sm, phases[b]))
    return out

  # Parameter groups that may differ across the problems of solve_many
  # (problem data and the start's initial barrier); every other leaf must
  # agree so its lax.cond branches stay real branches.
  _MANY_KEYS = ('x0', 'p', 'mu_init')
  uniform_branches = True   # solve_many: batch-uniform branches (see ippas.VMAP_AXIS)

  def solve_many(self, items, pad_to=None, verify=None):
    """Solve several problems of the SAME horizon at once (one vmapped,
    jitted IP-PAS solve per phase).  ``items``: list of (task, traj_init,
    start) where ``task`` differs only in problem data (x_0, x_goal, Qf,
    margin, ...), ``start`` is a start's phase-0 overrides (or None).
    ``pad_to`` pads the batch by repetition (one compile per size).
    ``verify``: optional list of callables f(xs, us) -> bool; an item whose
    accepted candidate passes stops updating (verified early exit) and the
    batch stops once every item is done.  Returns one dict per item with
    xs, us, cfs, returned, phases."""
    trans = self.transcription
    base = list(self.smoothing_schedule)
    n = len(items)
    B = max(n, pad_to or n)
    items = list(items) + [items[-1]] * (B - n)
    sts, tis = [], []
    for task, ti, st in items:
      st, ti = self._start_init(st or {}, ti)
      sts.append(st); tis.append(ti)
    nu = np.asarray(tis[0]['us']).shape[-1]
    x = np.stack([np.asarray(t['xs'], np.float64) for t in tis])
    w = np.stack([np.concatenate([np.asarray(t['us'], np.float64),
                                  np.zeros((trans.N, trans.nw - nu))], 1)
                  for t in tis])
    if not hasattr(self, '_vsolve'):
      self._vsolve = {}
    keep_task = self._task
    best = [(np.inf, None, None)] * B
    accepted = [None] * B
    done = [False] * B
    phases = [[] for _ in range(B)]
    try:
      for i_ph, phase in enumerate(base):
        ps = []
        for (task, _, _), st in zip(items, sts):
          ph = self._phase(phase)
          if i_ph == 0:
            ph.update(st)
          self.update(task)
          ps.append(self._params(ph))
        treedef = jax.tree.structure(ps[0])
        mask = {k: jax.tree.map(lambda _: k in self._MANY_KEYS, ps[0][k])
                for k in ps[0]}
        bmask = jax.tree.leaves(mask)
        leaves = [jax.tree.leaves(p) for p in ps]
        for k, b in enumerate(bmask):
          if not b and not all(np.array_equal(np.asarray(l[k]),
                                              np.asarray(leaves[0][k]))
                               for l in leaves):
            raise ValueError('solve_many: a non-problem parameter differs '
                             'across items')
        params = jax.tree.unflatten(treedef, [
            jp.stack([jp.asarray(l[k]) for l in leaves]) if b else leaves[0][k]
            for k, b in enumerate(bmask)])
        in_ax = jax.tree.unflatten(treedef, [0 if b else None for b in bmask])
        n_it = min(int(self._phase(phase)['iters']), self.options.max_iter)
        key = ('many', B, self.uniform_branches)
        fn = self._vsolve.get(key)
        args = (params, jp.asarray(x), jp.asarray(w), jp.asarray(n_it))
        if fn is None:
          f = jax.jit(jax.vmap(self.solver._solve_impl,
                               in_axes=(in_ax, 0, 0, None),
                               axis_name='many'))
          ippas.VMAP_AXIS[0] = 'many' if self.uniform_branches else None
          try:
            low = f.lower(*args)
          finally:
            ippas.VMAP_AXIS[0] = None
          opts = ippas.compile_options()
          fn = low.compile(compiler_options=opts) if opts else low.compile()
          self._vsolve[key] = fn
        S = fn(*args)
        x = np.asarray(S.cur.x); w = np.asarray(S.cur.w)
        it_b = np.asarray(S.it); st_b = np.asarray(S.status)
        bo = np.asarray(S.best_obj)
        bx = np.asarray(S.best_x); bw = np.asarray(S.best_w)
        ph0 = self._phase(phase)
        track = ph0.get('track_best', phase is base[-1])
        for b in range(B):
          if done[b]:
            continue
          phases[b].append(dict(phase=ph0, iterations=int(it_b[b]),
                                status=ippas.STATUS_NAMES.get(int(st_b[b]),
                                                              str(int(st_b[b])))))
          if self.best_tol is not None and track and float(bo[b]) < best[b][0]:
            best[b] = (float(bo[b]), bx[b], bw[b])
          if ph0.get('accept'):
            sm = ph0.get('smoothing', 1.0)
            if self.best_tol is not None and np.isfinite(float(bo[b])):
              accepted[b] = (bx[b], bw[b], i_ph, sm, True)
            elif accepted[b] is None:
              accepted[b] = (x[b], w[b], i_ph, sm, False)
            if (verify is not None and b < n and accepted[b][4]
                and accepted[b][2] == i_ph
                and verify[b](accepted[b][0], accepted[b][1][:, :nu])):
              done[b] = True
              phases[b][-1]['early_exit'] = True
        if all(done[:n]):
          break
    finally:
      self.update(keep_task)
    out = []
    last_sm = self._phase(base[-1]).get('smoothing', 1.0)
    for b in range(n):
      xb, wb, ret = x[b], w[b], 'last'
      if best[b][1] is not None:
        xb, wb, ret = best[b][1], best[b][2], 'best'
      if accepted[b] is not None:
        a = accepted[b]
        xb, wb = a[0], a[1]
        ret = ('accepted%d' if a[4] else 'fallback%d') % a[2]
      out.append({'xs': xb, 'us': wb[:, :nu], 'cfs': wb[:, nu:],
                  'returned': ret, 'phases': phases[b]})
    return out

  def solve(self, traj_init: dict, *, iterations: int = 500,
            verbose: bool = True):
    if not self.starts:
      return self._solve_one(traj_init, iterations=iterations, verbose=verbose)
    if getattr(self, 'batch_starts', False) and len(self.starts) > 1:
      results = []
      for i, (r, ret, sm, phs) in enumerate(self._solve_batch(traj_init)):
        ok = ret.startswith('accepted') or ret == 'best'
        obj = self.objective(r['xs'], np.concatenate([r['us'], r['cfs']], 1))
        results.append((not ok, obj, i, r, ret, sm, phs))
      return self._select(results)
    base = list(self.smoothing_schedule)
    results = []
    try:
      for i, st in enumerate(self.starts):
        st, ti = self._start_init(st, traj_init)
        first = dict(self._phase(base[0])); first.update(st)
        self.smoothing_schedule = [first] + base[1:]
        r = self._solve_one(ti, iterations=iterations, verbose=False)
        ok = self.returned.startswith('accepted') or self.returned == 'best'
        obj = self.objective(r['xs'], np.concatenate([r['us'], r['cfs']], 1))
        results.append((not ok, obj, i, r, self.returned,
                        getattr(self, 'returned_smoothing', None),
                        list(self.phases)))
    finally:
      self.smoothing_schedule = base
    return self._select(results)

  def _select(self, results):
    # Lowest planning objective wins (it already prices the goal error).
    # Ranking consistency first picked consistent plans that miss the goal
    # (e.g. a fingers clamp) over on-goal plans from the other start.
    results = sorted(results, key=lambda q: q[1])
    _, obj, i, r, self.returned, self.returned_smoothing, self.phases = results[0]
    self.start_used = i
    self.start_summary = [dict(start=q[2], consistent=not q[0], objective=q[1],
                               returned=q[4]) for q in sorted(results, key=lambda q: q[2])]
    # Every start's plan, by start index: (xs, us, cfs, returned smoothing multiplier).
    self.start_results = [(q[3]['xs'], q[3]['us'], q[3]['cfs'], q[5])
                          for q in sorted(results, key=lambda q: q[2])]
    r = dict(r)
    r['iterations'] = sum(q[3]['iterations'] for q in results)
    r['restorations'] = sum(q[3]['restorations'] for q in results)
    return r

  def _solve_one(self, traj_init: dict, *, iterations: int = 500,
                 verbose: bool = True):
    trans = self.transcription
    xs_init = np.asarray(traj_init['xs'], dtype=np.float64)
    us_init = np.asarray(traj_init['us'], dtype=np.float64)
    nu = us_init.shape[-1]
    schedule = self.smoothing_schedule or [(1.0, iterations)]

    cfs_init = traj_init.get('cfs')
    if cfs_init is None:
      cfs_init = (self.physics_forces(
                      xs_init, us_init,
                      self._phase(schedule[0]).get('smoothing', 1.0))
                  if self.cf_init == 'physics'
                  else np.zeros((trans.N, trans.nw - nu)))
    ws_init = np.concatenate([us_init, cfs_init], axis=1)

    tic = time.perf_counter()
    x, w = xs_init, ws_init
    total_it = total_resto = 0
    self.phases = []
    best = (np.inf, None, None)
    accepted = None   # (x, w, phase index, smoothing multiplier, consistent)
    # Lowest phase_probe value over the phases and that phase's iterate (a
    # later phase can lose what an earlier one reached; callers may keep it).
    self.probe_best = (np.inf, None, None)
    for i_ph, phase in enumerate(schedule):
      ph = self._phase(phase)
      if ph.get('rollout'):
        # Restart from the simulated trajectory of the current controls.
        xr, cr = self.rollout(x[0], w[:, :nu], ph.get('smoothing', 1.0))
        x, w = xr, np.concatenate([w[:, :nu], cr], axis=1)
      n_it = min(int(ph['iters']), self.options.max_iter)
      S = self.solver.solve(self._params(phase), x, w, max_iter=n_it)
      x = np.asarray(S.cur.x)
      w = np.asarray(S.cur.w)
      total_it += int(S.it)
      total_resto += int(S.n_resto)
      self.phases.append(dict(
          phase=ph, iterations=int(S.it),
          status=ippas.STATUS_NAMES.get(int(S.status), str(int(S.status)))))
      self.last_state = S
      # Optional per-phase probe (e.g. true-law miss of the current controls)
      # and abandon rule: give up on this start after a phase that is far off.
      pf = getattr(self, 'phase_probe', None)
      if pf is not None:
        v = float(pf(x, w[:, :nu]))
        self.phases[-1]['probe'] = v
        if v < self.probe_best[0]:
          self.probe_best = (v, x, w)
        ab = getattr(self, 'abandon_rule', None)
        if (ab is not None and int(S.status) != ippas.USER_STOP
            and ab(i_ph, v)):
          self.phases[-1]['abandoned'] = True
          break
      if int(S.status) == ippas.USER_STOP:
        # In-loop verified stop: this phase's iterate passed the true-law check.
        accepted = (np.asarray(S.best_x), np.asarray(S.best_w), i_ph,
                    ph.get('smoothing', 1.0), True)
        self.phases[-1]['early_exit'] = True
        break
      # Only the final phase: earlier phases (contact discovery) can hold
      # exactly feasible static iterates that are not solutions.
      track = ph.get('track_best', phase is schedule[-1])
      if (self.best_tol is not None and track
          and float(S.best_obj) < best[0]):
        best = (float(S.best_obj), np.asarray(S.best_x), np.asarray(S.best_w))
      if ph.get('accept'):
        # Continuation step (e.g. lower smoothing).  The result is the last
        # such phase that found an iterate within best_tol (the lowest
        # smoothing reached consistently); the first such phase's final
        # iterate is the fallback.  Every phase runs, warm-started from the
        # previous phase's final iterate.
        sm = ph.get('smoothing', 1.0)
        if self.best_tol is not None and np.isfinite(float(S.best_obj)):
          accepted = (np.asarray(S.best_x), np.asarray(S.best_w), i_ph, sm,
                      True)
        elif accepted is None:
          accepted = (x, w, i_ph, sm, False)
        # Optional verified early exit: stop the continuation once the
        # consistent candidate passes a caller-supplied check (e.g. its
        # controls reach the target under the unsmoothed law).
        vf = getattr(self, 'verify_fn', None)
        if vf is not None and accepted[4] and accepted[2] == i_ph and vf(
            accepted[0], accepted[1][:, :nu]):
          self.phases[-1]['early_exit'] = True
          break
      # Any phase (incl. discovery): the check depends on the controls only,
      # so a passing iterate is valid regardless of its consistency.
      vf = getattr(self, 'verify_fn', None)
      if (vf is not None and getattr(self, 'verify_any_phase', False)
          and not ph.get('accept') and vf(x, w[:, :nu])):
        accepted = (x, w, i_ph, ph.get('smoothing', 1.0), True)
        self.phases[-1]['early_exit'] = True
        break
    self.returned = 'last'
    self.returned_smoothing = self._phase(schedule[-1]).get('smoothing', 1.0)
    if best[1] is not None:
      x, w = best[1], best[2]
      self.returned = 'best'
    if accepted is not None:
      x, w = accepted[0], accepted[1]
      self.returned = ('accepted%d' if accepted[4] else 'fallback%d') % accepted[2]
      self.returned_smoothing = accepted[3]
    total_time = time.perf_counter() - tic
    status = ippas.STATUS_NAMES.get(int(S.status), str(int(S.status)))
    if verbose:
      print(f'''
Method: {self.__class__.__name__}
  total time: {total_time:.6f} sec
  solver status: {status}
  iterations: {total_it} (restorations: {total_resto})
''')
    return {
        'xs': x,
        'us': w[:, :nu],
        'cfs': w[:, nu:],
        'status': status,
        'iterations': total_it,
        'restorations': total_resto,
    }
