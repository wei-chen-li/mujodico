"""LMS/MPCC warm start followed by full LPCC mode search and branch NLPs."""
import time

import jax
import jax.numpy as jp
import numpy as np

from mujodico import trajopt
from mujodico.examples.tasks.task import state_cost, control_cost
from mujodico.trajopt._src.stagewise_nlp_model import StagewiseNLPModel


class MosekCompliantLMS:
  """Experimental undamped normal-contact variant; original task is unchanged.

  MOSEK solves linear objectives and affine disjunctions. IPOPT provides the
  nonlinear warm start and validates each proposed mode assignment. Only
  independently feasible, strictly improving branch solutions are accepted.
  This is a finite-radius mode-search experiment, not a convergence-certified
  implementation of the full MPECopt algorithm.
  """

  def __init__(self, task):
    if task.quaternion_addrs:
      raise ValueError('This experimental method requires Euclidean states.')
    self.task = task
    dynamics, beta, _, bounds = trajopt.compliant_contact_transcription(
        task.model, task.u_bounds, planar_normal=task.planar_normal,
        reference_state=None if task.planar_normal is not None else task.x_0)
    self.dynamics, self.beta, self.w_bounds = dynamics, beta, bounds
    self._batch_beta = jax.jit(jax.vmap(beta))
    self.nw = len(bounds[0])
    nc = self.nw-task.nu
    N, nx, nw = task.horizon, task.nx, self.nw
    self.common = dict(
        N=N, nx=nx, nu=nw,
        local_cost=lambda x, w, xn, k, p: (
            state_cost(task.Q, task.x_goal, x, ())
            + control_cost(task.R, task.u_ref, w[:task.nu])),
        terminal_cost=lambda x, p: state_cost(task.Qf, task.x_goal, x, ()),
        initial_equality_constraint=lambda x, p: x-task.x_0,
        local_inequality_constraint=lambda x, w, xn, k, p: beta(x, w, xn),
        x_bounds=task.x_bounds, u_bounds=bounds,
        gauss_newton=False,
    )
    self.nlp = StagewiseNLPModel(
        **self.common,
        local_equality_constraint=lambda x, w, xn, k, p: xn-dynamics(x, w),
        params=jp.array(0.))
    self.pairs = np.array([
        (k*(nx+nw)+nx+task.nu+c, nx+k*(nx+nc)+nx+c)
        for k in range(N) for c in range(nc)], dtype=int)
    # Product homotopy generates an initialization only. It is never used
    # to form the LPCC, which retains the binary contact disjunctions.
    def warm_equality(x, w, xn, k, sigma):
      return jp.concatenate([
          xn-dynamics(x, w), w[task.nu:]*beta(x, w, xn)-sigma])

    self._warm_equality = warm_equality
    self.warm_solver = None

  def metrics(self, z, *, force_tol=.1, gap_tol=1e-3):
    """Physical diagnostics of the packed trajectory, with force = impulse/dt."""
    xs, ws = self.nlp._unpack(np.asarray(z))
    cols, rows = self.pairs.T
    c = np.asarray(self.nlp.constraints(z))
    lb, ub = self.nlp.constraint_bounds
    vlb, vub = self.nlp.var_bounds
    alpha, beta = z[cols], c[rows]
    nc = self.nw-self.task.nu
    # Evaluate h separately: beta(x,[u,0],xnext) is exactly predicted gap.
    ws_zero = jp.asarray(ws).at[:, self.task.nu:].set(0.)
    h = np.asarray(self._batch_beta(
        jp.asarray(xs[:-1]), ws_zero, jp.asarray(xs[1:])))
    force = ws[:, self.task.nu:]/self.task.model.opt.timestep
    # Recover actual signed distance at each stage by setting vnext=0.
    next_zero_v = jp.asarray(xs[1:]).at[:, self.task.model.nq:].set(0.)
    phi = np.asarray(self._batch_beta(
        jp.asarray(xs[:-1]), ws_zero, next_zero_v))
    violation = max(0., np.max(lb-c, initial=0), np.max(c-ub, initial=0),
                    np.max(vlb-z, initial=0), np.max(z-vub, initial=0),
                    np.max(np.abs(np.minimum(alpha, beta)), initial=0))
    if not np.isfinite(z).all() or not np.isfinite(c).all():
      violation = np.inf
    weak = np.max(np.abs(force), axis=1) <= force_tol
    separated = np.min(phi, axis=1) > gap_tol
    force_stages = np.flatnonzero(~weak)
    first_force = int(force_stages[0]) if len(force_stages) else None
    after_contact = (np.arange(self.task.horizon) > first_force
                     if first_force is not None else np.zeros(self.task.horizon, dtype=bool))
    post_separation = separated & after_contact
    edges = np.diff(np.r_[False, post_separation, False].astype(int))
    intervals = [[int(a), int(b)] for a, b in
                 zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
    return dict(
        objective=self.nlp.objective(z), mpcc_violation=float(violation),
        complementarity_product=float(np.max(np.abs(alpha*beta), initial=0)),
        goal_error=float(state_cost(self.task.Q, self.task.x_goal, xs[-1], ())),
        weak_force_stages=int(weak.sum()),
        separated_stages=int(separated.sum()),
        weak_touch_stages=int((weak & ~separated).sum()),
        separated_weak_stages=int((weak & separated).sum()),
        last_second_separated_stages=int(separated[
            -round(1/self.task.model.opt.timestep):].sum()),
        first_force_stage=first_force,
        post_contact_separated_stages=int(post_separation.sum()),
        post_contact_separation_intervals=intervals,
        max_gap=float(phi.max()), min_gap=float(phi.min()),
        terminal_box_position=xs[-1, 2:5].tolist(),
        force_tol_N=force_tol, gap_tol_m=gap_tol,
        predicted_gap=h.reshape(-1).tolist(), actual_gap=phi.reshape(-1).tolist(),
        normal_force=force.reshape(-1).tolist(), contacts_per_stage=nc)

  def warm_start(self, traj_init, *, iterations=1000, verbose=True):
    task = self.task
    if self.warm_solver is None:
      self.warm_solver = trajopt.IpoptTrajOpt(
          **(self.common | {'gauss_newton': True}),
          local_equality_constraint=self._warm_equality,
          params_trace=jp.array(1e-4))
    xs, ws = self.nlp._unpack(self.pack_trajectory(traj_init))
    history = []
    candidates = []
    for sigma in (1e-4, 1e-6, 1e-8, 1e-10):
      xs, ws, info = self.warm_solver.solve(
          jp.array(sigma), xs, ws, max_iter=iterations,
          tol=1e-8, constr_viol_tol=1e-8, bound_relax_factor=0.,
          print_level=5 if verbose else 0)
      warm_nlp = self.warm_solver._nlp
      warm_z = warm_nlp._pack(xs, ws)
      constraints = warm_nlp.constraints(warm_z)
      lower, upper = warm_nlp.constraint_bounds
      history.append(dict(sigma=sigma, status=int(info['status']),
                          objective=float(info['obj_val']),
                          constraint_violation=float(max(
                              0., np.max(lower-constraints, initial=0),
                              np.max(constraints-upper, initial=0)))))
      print('Warm start:', history[-1], flush=True)
      candidates.append(self.nlp._pack(xs, ws))
    for z in reversed(candidates):
      cols, rows = self.pairs.T
      # Compare both factors in gap units. Stiffness is constant here.
      J = self._jacobian(z)
      compliance = np.asarray(J[rows, cols]).reshape(-1)
      active = z[cols]*compliance > self.nlp.constraints(z)[rows]
      polished, info = trajopt.solve_branch(
          self.nlp, z, self.pairs, active, max_iter=iterations,
          verbose=verbose, exact_hessian=False)
      metrics = self.metrics(polished)
      print('Warm branch:', int(info['status']), metrics['objective'],
            metrics['mpcc_violation'], flush=True)
      if metrics['mpcc_violation'] <= 1e-6:
        return polished, history
    raise RuntimeError('Warm branches are not MPCC feasible; no LPCC comparison made.')

  def pack_trajectory(self, trajectory):
    """Preserve the supplied trajectory, converting forces to impulses."""
    task = self.task
    impulses = trajectory.get('impulses')
    if impulses is None:
      forces = trajectory.get('cfs', np.zeros((task.horizon, self.nw-task.nu)))
      impulses = np.asarray(forces)*task.model.opt.timestep
    return self.nlp._pack(np.asarray(trajectory['xs']),
                          np.c_[trajectory['us'], impulses])

  def direct_search(self, trajectory, *, radii, iterations, time_limit, verbose):
    """Test each LPCC directly at the same supplied, possibly infeasible point."""
    nominal = self.pack_trajectory(trajectory)
    radii, history, proposals = tuple(radii), [], {}
    candidates = []
    cols, rows = self.pairs.T
    for index, rho in enumerate(radii):
      lpcc = trajopt.solve_lpcc(self.nlp, nominal, self.pairs, rho,
                               time_limit=time_limit, verbose=verbose)
      record = dict(rho=rho, status=lpcc.status, termination=lpcc.termination,
                    linear_objective=lpcc.objective, lower_bound=lpcc.bound,
                    linear_violation=lpcc.violation)
      history.append(record)
      if lpcc.direction is not None:
        trial = nominal + lpcc.direction
        biactive = (abs(lpcc.alpha) <= 1e-8) & (abs(lpcc.beta) <= 1e-8)
        active = lpcc.active & ~biactive
        inactive_stages = (~active).reshape(self.task.horizon, -1).all(axis=1)
        record.update(active_modes=active.tolist(),
                      zero_impulse_stages=int(inactive_stages.sum()),
                      biactive_pairs=np.flatnonzero(biactive).tolist(),
                      affine_alpha=lpcc.alpha.tolist(),
                      affine_beta=lpcc.beta.tolist(),
                      trial_metrics=self.metrics(trial))
        proposals[f'lpcc_{index}'] = trial
        candidates.append((index, trial, active))
      print('Direct LPCC:', {k: v for k, v in record.items()
                            if k not in ('active_modes', 'affine_alpha', 'affine_beta',
                                         'trial_metrics')}, flush=True)

    best, best_cost = None, np.inf
    for index, trial, active in candidates:
      candidate, info = trajopt.solve_branch(
          self.nlp, trial, self.pairs, active, max_iter=iterations, verbose=verbose)
      metrics = self.metrics(candidate)
      constraints = self.nlp.constraints(candidate)
      selected_factors = np.where(active, constraints[rows], candidate[cols])
      branch_violation = max(metrics['mpcc_violation'], np.max(abs(selected_factors)))
      feasible = branch_violation <= 1e-6
      history[index].update(branch_status=int(info['status']),
                            branch_feasible=feasible, branch_violation=float(branch_violation),
                            branch_metrics=metrics)
      proposals[f'branch_{index}'] = candidate
      if feasible and metrics['objective'] < best_cost:
        best, best_cost = candidate, metrics['objective']
      print('Branch validation:', radii[index], info['status'], feasible,
            metrics['objective'], branch_violation, flush=True)
    return nominal, best, history, proposals

  def _jacobian(self, z):
    from scipy import sparse
    indices = np.asarray(self.nlp.jacobian_structure())
    return sparse.coo_matrix((self.nlp.jacobian_entries(z), indices.T),
                             shape=(self.nlp.num_constraints, self.nlp.num_vars)).tocsr()

  def improve(self, z, *, radii=(.01, .05, .2), rounds=2, iterations=1000,
              time_limit=30., verbose=False):
    history = []
    for iteration in range(rounds):
      improved = False
      for rho in radii:
        before = self.metrics(z)
        lpcc = trajopt.solve_lpcc(self.nlp, z, self.pairs, rho,
                                  time_limit=time_limit, verbose=verbose)
        record = dict(round=iteration, rho=rho, status=lpcc.status,
                      termination=lpcc.termination, linear_objective=lpcc.objective,
                      lower_bound=lpcc.bound, linear_violation=lpcc.violation,
                      objective_before=before['objective'], accepted=False)
        if lpcc.direction is not None and lpcc.violation <= 1e-6:
          cols, rows = self.pairs.T
          # At a biactive pair both binary choices describe the same LPCC
          # point. Choose the inactive branch, which permits a positive gap.
          active = lpcc.active & (lpcc.alpha > 1e-8)
          record['inactive_pairs'] = int((~active).sum())
          record['active_modes'] = active.tolist()
          record['biactive_inactive_ties'] = int((lpcc.active & ~active).sum())
          record['released_positive_impulse_pairs'] = int(
              ((~active) & (z[cols] > 1e-6)).sum())
          candidate, info = trajopt.solve_branch(
              self.nlp, z, self.pairs, active,
              max_iter=iterations, verbose=verbose)
          after = self.metrics(candidate)
          record.update(branch_status=int(info['status']),
                        branch_returned_feasible=info['returned_best_feasible'],
                        objective_after=after['objective'],
                        mpcc_violation=after['mpcc_violation'],
                        separated_stages=after['separated_stages'],
                        weak_touch_stages=after['weak_touch_stages'])
          if (after['mpcc_violation'] <= 1e-6
              and after['objective'] < before['objective']-1e-7):
            z, improved, record['accepted'] = candidate, True, True
        print('LPCC:', {key: value for key, value in record.items()
                         if key != 'active_modes'}, flush=True)
        history.append(record)
      if not improved:
        break
    return z, history

  def solve(self, traj_init, *, iterations=1000, verbose=False):
    start = time.perf_counter()
    z, warm_history = self.warm_start(traj_init, iterations=iterations, verbose=verbose)
    baseline = z.copy()
    z, history = self.improve(z, iterations=iterations, verbose=verbose)
    xs, ws = self.nlp._unpack(z)
    return dict(xs=xs, us=ws[:, :self.task.nu],
                cfs=ws[:, self.task.nu:]/self.task.model.opt.timestep,
                impulses=ws[:, self.task.nu:], baseline=baseline,
                baseline_metrics=self.metrics(baseline), metrics=self.metrics(z),
                warm_history=warm_history, lpcc_history=history,
                solve_time=time.perf_counter()-start, status='mode_search_complete')
