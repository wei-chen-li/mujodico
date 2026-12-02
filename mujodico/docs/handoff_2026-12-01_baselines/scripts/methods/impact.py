"""IMPACT (Li, Gong, Chalvatzaki, arXiv 2605.09127, RSS 2026): implicit active-set augmented Lagrangian for CITO.

Official solver core (C++ AuLa, github.com/JonasPflaume/IMPACT) through the JAX front end of the fork
github.com/wei-chen-li/IMPACT (impact.jax.MultipleShootingSolver).  The model is this repository's contact-implicit
complementarity transcription (Anitescu pyramidal / frictionless / Stewart-Trinkle elliptic), wrapped by
mujodico.examples.methods.impact_contact_implicit.ImpactContactImplicit (independent_next_state=False), with the
task's own quadratic cost (Q, R, Qf).

Needs the IMPACT venv (casadi 3.7 + impact; ROOT/.venv site-packages appended):
    /storage/ice1/5/3/gchou3/ext_baselines/venvs/impact/bin/python run_baseline.py --method impact ...

AuLa hyperparameters = paper Table II (CITO), per family (see FAMILIES); every other AulaConfig field = solver
default.  Initial guess = task.xs_init (linear x0 -> goal on cost-weighted coordinates, = IMPACT's own default state
guess) and all-zero controls / contact forces (the paper's all-zero init).

opts: family ('box' | 'T' | 'allegro_mpc'; default by task name), verbose (False), jit (True),
      time_limit (1500 s wall per solve; on expiry the last Gauss-Newton iterate is returned; 0 = no limit),
      jac ('structured': compressed forward-mode Jacobian on the declared pattern, see make_structured_jacobian;
           'dense': the fork's jax.jacfwd over all of z),
      sparse_cost (True: knot-block Jacobian pattern for the cost rows, see _install_cost_sparsity),
      any AulaConfig field (overrides the family values), e.g. --opt max_outer_iters=200.
"""
import time

import numpy as np

# Paper Table II.  'box' = push-box CITO column, 'T' = push-T CITO column, 'allegro_mpc' = Allegro CI-MPC column
# (as in the official python/examples/allegro/task.py; meant for receding-horizon warm starts, not used by default).
FAMILIES = {
    'box': dict(rho_scale=1.1, safeguard_factor=1e6, max_outer_iters=1000, outer_tol_h=1e-5, outer_tol_g=1e-5,
                outer_tol_comp=1e-5, max_inner_iters=50, inner_tol_final=1e-3, newton_max_iter=50, newton_tol=1e-6,
                newton_regularization=2e-5),
    'T': dict(rho_scale=1.1, safeguard_factor=1e6, max_outer_iters=1000, outer_tol_h=1e-5, outer_tol_g=1e-5,
              outer_tol_comp=1e-5, max_inner_iters=50, inner_tol_final=1e-3, newton_max_iter=200, newton_tol=1e-6,
              newton_regularization=5e-5),
    'allegro_mpc': dict(rho_max=1e3, rho_scale=5.0, dynamics_scale=25.0, comp_scale=1.0, max_outer_iters=10,
                        outer_tol_h=1e-3, outer_tol_comp=1e-3, outer_tol_g=1e-3, max_inner_iters=5,
                        newton_max_iter=30, newton_step_tol=1e-5, newton_tol=1e-5, newton_regularization=1e-6),
}


def _install_cost_sparsity():
  """Tighter (still conservative) structural Jacobian pattern for the wrapper's cost residual.

  The fork's impact.jax.shooting._jacobian_sparsity declares every row of a user-defined cost_residual dense in all
  n_opt columns (only its stock MPCCStage cost gets a per-knot pattern).  With the wrapper's per-knot quadratic cost
  that makes J_c^T J_c a dense n_opt x n_opt block, and the sparse saddle factorization dominates the solve (T-hard:
  3.7 s of 4.5 s per Gauss-Newton step).  The cost rows of ImpactContactImplicit are knot-local by construction
  (state rows of knot k depend on X[k] only, control rows on U[k][:nu], terminal rows on X[N]), so we declare that
  block pattern.  Jacobian values are unchanged (a superset of the true nonzeros; checked by impact_profile.py);
  only the C++ side's structural zeros differ.  Applied to stages that carry a `_knot_cost` = (rows_per_state_knot,
  nu) attribute; every other stage uses the original function."""
  from impact.jax import shooting as S
  if getattr(S._jacobian_sparsity, '_bl_patched', False):
    return
  orig = S._jacobian_sparsity
  from impact.mpcc import ConstraintKind

  def patched(desc, t):
    kc = getattr(t.stage, '_knot_cost', None)
    if kc is None or t.single:
      return orig(desc, t)
    rs, nu_ctrl = kc
    rows, cols = [], []
    row = 0

    def add(count, columns):
      nonlocal row
      columns = list(columns)
      for r in range(row, row + count):
        rows.extend([r] * len(columns))
        cols.extend(columns)
      row += count

    for k in range(t.horizon):
      add(rs, range(k * t.nx, (k + 1) * t.nx))
    for k in range(t.horizon):
      add(nu_ctrl, range(t.state_size + k * t.nu, t.state_size + k * t.nu + nu_ctrl))
    add(rs, range(t.horizon * t.nx, (t.horizon + 1) * t.nx))

    # --- below: identical to the fork's _jacobian_sparsity (multiple shooting branch) ---
    def stage_rows(dim, *, defects=False):
      for k in range(t.horizon):
        columns = list(range(k * t.nx, (k + 1) * t.nx))
        columns.extend(range(t.state_size + k * t.nu, t.state_size + (k + 1) * t.nu))
        if defects:
          columns.extend(range((k + 1) * t.nx, (k + 2) * t.nx))
        add(dim, columns)

    for constraint in desc.constraints:
      if constraint.kind is ConstraintKind.COMPLEMENTARITY:
        stage_rows(t.nc)
        stage_rows(t.nc)
      elif constraint.name == 'fix_point':
        for i in range(t.nx):
          add(1, [i])
      elif constraint.name == 'dynamics':
        stage_rows(t.nx, defects=True)
      else:
        dim = {'physics': t.ndyn, 'dynamics': t.ndyn, 'equality': t.neq, 'inequality': t.nineq}[constraint.name]
        stage_rows(dim)
    return rows, cols

  patched._bl_patched = True
  S._jacobian_sparsity = patched


class _Deadline(Exception):
  pass


_WATCH = dict(deadline=None, z=None, n_jac=0)


def _install_watch():
  """Wall-clock budget for one solve (the AuLa core has no time limit).  Every JAX callback the C++ solver calls goes
  through impact.jax.mpcc._float64_evaluator; we wrap it to (a) remember the primal point of the latest Jacobian
  evaluation (= the current Gauss-Newton iterate) and (b) raise once the deadline has passed.  The solve then aborts
  and the method returns that last iterate.  Evaluation results are untouched."""
  from impact.jax import mpcc as MP
  if getattr(MP._float64_evaluator, '_bl_patched', False):
    return
  orig = MP._float64_evaluator

  def patched(fn, jit):
    ev = orig(fn, jit)

    def watched(z, p):
      d = _WATCH['deadline']
      if d is not None and time.perf_counter() > d:
        _WATCH['fired'] = True
        raise _Deadline('IMPACT wall-clock budget exhausted')
      out = ev(z, p)
      if getattr(out, 'ndim', 0) == 2:
        _WATCH['z'] = np.array(z, np.float64, copy=True)
        _WATCH['n_jac'] += 1
      return out
    watched.__wrapped__ = fn
    return watched

  patched._bl_patched = True
  MP._float64_evaluator = patched


# ---------------------------------------------------------------------------------------------------------------
# Structured (compressed forward-mode) Jacobian.
#
# The fork's build_mpcc hands the C++ core `jax.jacfwd(residual)`: one JVP per decision variable (n_opt = 1050 on
# PushBox2d, ~2000 on T, more on Fingers/Gripper), each pushing a tangent through every knot's MJX step.  But every
# residual row of the multiple-shooting MPCC depends only on (x_k, w_k, x_{k+1}) of one stage (cost rows: one knot;
# fix_point: x_0).  We colour the columns of the declared Jacobian pattern (greedy colouring of the column
# intersection graph, so two columns sharing a row never share a colour; typically 2 nx + nw colours, independent of
# N), evaluate J @ S for the 0/1 seed matrix S with one vmapped JVP per colour, and decompress J[r, c] =
# (J S)[r, colour(c)] on the declared pattern.  This is the same residual function and the same forward-mode
# derivative, so values match jacfwd up to round-off (checked: scripts/impact_jaccheck.py).  The C++ callback wants a
# dense row-major (n_res x n_opt) array of which it reads only the declared entries, so we keep one preallocated
# dense buffer whose off-pattern entries stay zero and only rewrite the nnz pattern entries per call.
# The patch intercepts impact.jax.mpcc._core.build_subproblem_from_callbacks and swaps its `jacobian` argument;
# every other callback (residual, gh, dual evaluators, objective) is the fork's own.  `--opt jac=dense` disables it.
# ---------------------------------------------------------------------------------------------------------------
_JAC = dict(mode='structured', last=None)


def _greedy_colouring(rows, cols, n_cols):
  import scipy.sparse as sp
  P = sp.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(int(max(rows)) + 1, n_cols))
  P.data[:] = 1
  A = (P.T @ P).tocsr()            # column intersection graph
  colour = -np.ones(n_cols, np.int64)
  for c in range(n_cols):
    nb = A.indices[A.indptr[c]:A.indptr[c + 1]]
    used = set(colour[nb][colour[nb] >= 0].tolist())
    k = 0
    while k in used:
      k += 1
    colour[c] = k
  # validity: within every row all colours distinct
  Pc = P.tocsr()
  for r in range(Pc.shape[0]):
    cc = colour[Pc.indices[Pc.indptr[r]:Pc.indptr[r + 1]]]
    assert len(np.unique(cc)) == len(cc), 'invalid colouring'
  return colour


def make_structured_jacobian(raw_residual, n_opt, n_res, rows, cols, jit=True):
  """Return f(z, p) -> dense (n_res, n_opt) numpy array, exact on the pattern (rows, cols), zero elsewhere."""
  import jax
  import jax.numpy as jnp
  from impact.jax.mpcc import _enable_x64
  rows = np.asarray(rows, np.int64)
  cols = np.asarray(cols, np.int64)
  colour = _greedy_colouring(rows, cols, n_opt)
  n_col = int(colour.max()) + 1
  seeds = np.zeros((n_col, n_opt))
  seeds[colour, np.arange(n_opt)] = 1.0
  with _enable_x64():
    S = jnp.asarray(seeds, jnp.float64)
    pick_c = jnp.asarray(colour[cols])
    pick_r = jnp.asarray(rows)

    def compressed_vals(z, p):
      f = lambda zz: raw_residual(zz, p)
      JS = jax.vmap(lambda s: jax.jvp(f, (z,), (s,))[1])(S)       # (n_col, n_res)
      return JS[pick_c, pick_r]

    fn = jax.jit(compressed_vals) if jit else compressed_vals
  buf = np.zeros((n_res, n_opt))
  flat = rows * n_opt + cols

  def jacobian(z, p):
    with _enable_x64():
      vals = np.asarray(fn(jnp.asarray(z, jnp.float64), jnp.asarray(p, jnp.float64)))
    buf.reshape(-1)[flat] = vals
    return buf

  jacobian.n_colours = n_col
  return jacobian


def _install_structured_jac():
  from impact.jax import mpcc as MP
  if getattr(MP._core, '_bl_proxy', False):
    return
  real = MP._core

  class _CoreProxy:
    _bl_proxy = True

    def __getattr__(self, name):
      return getattr(real, name)

    def build_subproblem_from_callbacks(self, spec, residual, jacobian, gh, duals, obj, obj_grad, stat, sparsity):
      if _JAC['mode'] == 'structured' and sparsity is not None:
        raw = residual.__wrapped__
        n_res = spec.layout.n_cost + spec.layout.n_dual
        rows, cols = sparsity
        sj = make_structured_jacobian(raw, spec.n_opt, n_res, rows, cols)
        dense_watch = jacobian

        def jac(z, p):
          d = _WATCH['deadline']
          if d is not None and time.perf_counter() > d:
            _WATCH['fired'] = True
            raise _Deadline('IMPACT wall-clock budget exhausted')
          out = sj(z, p)
          _WATCH['z'] = np.array(z, np.float64, copy=True)
          _WATCH['n_jac'] += 1
          return out
        jac.n_colours = sj.n_colours
        _JAC['last'] = dict(structured=jac, dense=dense_watch, residual=residual, rows=rows, cols=cols,
                            n_res=n_res, n_opt=spec.n_opt, n_params=spec.n_params, n_colours=sj.n_colours)
        jacobian = jac
      else:
        _JAC['last'] = dict(dense=jacobian, residual=residual, rows=sparsity[0] if sparsity else None,
                            cols=sparsity[1] if sparsity else None, n_opt=spec.n_opt, n_params=spec.n_params)
      return real.build_subproblem_from_callbacks(spec, residual, jacobian, gh, duals, obj, obj_grad, stat, sparsity)

  MP._core = _CoreProxy()


def tag_stage(stage, task):
  stage._knot_cost = (task.nx + 4 * len(task.quaternion_w_idxs), task.nu)


def family_for(task_name):
  # PushT* -> T column; everything else (incl. tasks the paper did not run) -> push-box CITO column.
  return 'T' if task_name.startswith('PushT') else 'box'


class _Impact:
  def __init__(self, task_name, opts):
    self.opts = dict(opts)
    self.family = self.opts.pop('family', family_for(task_name))
    self.verbose = bool(self.opts.pop('verbose', False))
    self.jit = bool(self.opts.pop('jit', True))
    self.cfg = dict(FAMILIES[self.family])
    self.sparse_cost = bool(self.cfg.pop('sparse_cost', True))
    self.cfg.update(self.opts)
    self.sparse_cost = bool(self.cfg.pop('sparse_cost', self.sparse_cost))
    self.time_limit = float(self.cfg.pop('time_limit', 1500.0))   # seconds per solve; 0 = none
    self.jac = str(self.cfg.pop('jac', 'structured'))               # 'structured' | 'dense' (fork's jacfwd)
    self.m = None

  def solve(self, task, seed):
    import impact  # noqa: F401  (must be imported before casadi; see impact/__init__.py)
    import jax
    from mujodico.examples.methods.impact_contact_implicit import ImpactContactImplicit
    from mujodico.examples.methods import util
    t0 = time.perf_counter()
    _install_watch()
    _install_structured_jac()
    _JAC['mode'] = self.jac
    if self.m is None:
      self.m = ImpactContactImplicit(task, jit=self.jit)
    else:
      self.m.update(task)
    if self.sparse_cost:
      _install_cost_sparsity()
      tag_stage(self.m.stage, task)
    for k, v in self.cfg.items():
      if not hasattr(self.m.config, k):
        raise ValueError(f'unknown AulaConfig field {k}')
      setattr(self.m.config, k, v)
    t_build = time.perf_counter() - t0
    trans = self.m.transcription
    N, nx, nw, nu = trans.N, trans.nx, trans.nw, task.nu
    _WATCH.update(deadline=(time.perf_counter() + self.time_limit) if self.time_limit else None, z=None, n_jac=0, fired=False)
    t1 = time.perf_counter()
    info = dict(family=self.family, cfg=self.cfg, sparse_cost=self.sparse_cost, time_limit=self.time_limit, jac=self.jac,
                device=str(jax.devices()[0].platform),
                build_time=t_build)
    try:
      r = self.m.solve({'xs': task.xs_init, 'us': np.zeros((task.horizon, nu))},
                       iterations=int(self.cfg['max_outer_iters']), verbose=self.verbose)
      sol = r['info']
      xs, ws = np.asarray(r['xs']), np.hstack((np.asarray(r['us']), np.asarray(r['cfs'])))
      info.update(status=sol.status_message, converged=bool(sol.converged), timed_out=False,
                  outer_iterations=int(sol.outer_iterations), inner_iterations=int(sol.total_inner_iterations),
                  gn_iterations=int(sol.total_gn_iterations), objective=float(sol.objective_value),
                  complementarity_violation=float(sol.complementarity_violation),
                  dynamics_violation=float(sol.dynamics_violation),
                  inequality_violation=float(sol.inequality_violation),
                  equality_violation=float(sol.equality_violation),
                  stationarity_violation=float(sol.stationarity_violation),
                  solver_time=float(sol.solve_time), eval_time=float(sol.eval_time),
                  factor_time=float(sol.factor_time))
    except Exception as e:  # deadline (or a solver failure): fall back to the last Gauss-Newton iterate
      if _WATCH['z'] is None:
        raise
      z = _WATCH['z']
      xs = z[:(N + 1) * nx].reshape(N + 1, nx)
      ws = z[(N + 1) * nx:].reshape(N, nw)
      info.update(status=f'aborted: {type(e).__name__}: {str(e)[:200]} -> last GN iterate', converged=False,
                  timed_out=bool(_WATCH.get('fired')))
    finally:
      _WATCH['deadline'] = None
    info['wall_solve'] = time.perf_counter() - t1
    info['jacobian_evals'] = int(_WATCH['n_jac'])
    info['n_colours'] = (_JAC['last'] or {}).get('n_colours')
    info['s_per_gn'] = info['wall_solve'] / max(1, info['jacobian_evals'])
    # Our own residuals of the returned iterate (same definitions for converged and aborted solves).
    with jax.default_device(jax.devices('cpu')[0]):
      st = self.m.stage
      dyn = np.asarray(jax.vmap(lambda x, w: st.step(x, w, None))(xs[:-1], ws))
      G = np.asarray(jax.vmap(lambda x, w: st.G(x, w, None))(xs[:-1], ws))
      H = np.asarray(jax.vmap(lambda x, w: st.H(x, w, None))(xs[:-1], ws))
    info['own_dyn_defect_max'] = float(np.abs(xs[1:] - dyn).max())
    info['own_x0_err'] = float(np.abs(xs[0] - np.asarray(task.x_0)).max())
    info['own_comp_max'] = float(np.abs(np.minimum(G, H)).max()) if G.size else 0.0
    info['own_comp_neg'] = float(max(0.0, -G.min(), -H.min())) if G.size else 0.0
    us = np.asarray(ws[:, :nu], np.float64)
    lb, ub = (np.asarray(b, np.float64) for b in task.u_bounds)
    finite = bool(np.isfinite(us).all())
    us_c = np.clip(us, lb, ub) if finite else us
    info['plan_goal'] = float(util.state_cost(task.Q, task.x_goal, xs[-1], task.quaternion_w_idxs)) if finite else None
    Qm = np.asarray(getattr(task, 'metric_Q', task.Q))
    info['plan_metric'] = float(util.state_cost(Qm, task.x_goal, xs[-1], task.quaternion_w_idxs)) if finite else None
    info['u_clip_max'] = float(np.max(np.abs(us_c - us))) if finite else None
    info['finite'] = finite
    return dict(us=us_c, info=info)



def make(task_name, opts):
  return _Impact(task_name, opts)
