"""Full LPCC linearization, with exact binary disjunctions solved by MOSEK.

Ordinary constraints and bounds come from an AbstractNLPModel. Each pair is
(variable column, constraint row): 0 <= z[col] perp c(z)[row] >= 0.
All ordinary rows, including inactive inequalities, are retained. The
complementarity product is never differentiated. MOSEK is an optional import.
"""
from dataclasses import dataclass
import sys

import numpy as np
from scipy import sparse


@dataclass
class LPCCResult:
  direction: np.ndarray | None
  active: np.ndarray | None
  objective: float | None
  bound: float | None
  status: str
  termination: str
  alpha: np.ndarray | None = None
  beta: np.ndarray | None = None
  violation: float | None = None
  residuals: dict | None = None


def _bound_keys(mosek, lower, upper):
  return [mosek.boundkey.fx if l == u else
          mosek.boundkey.ra if np.isfinite(l) and np.isfinite(u) else
          mosek.boundkey.lo if np.isfinite(l) else
          mosek.boundkey.up if np.isfinite(u) else mosek.boundkey.fr
          for l, u in zip(lower, upper)]


def solve_lpcc(nlp, nominal, pairs, rho, *, time_limit=30.0,
               relative_gap=1e-6, verbose=False):
  """Solve the full affine MPCC in a finite infinity-norm trust region.

  rho may be a scalar or positive vector of coordinate radii. Big-M bounds
  are derived by interval arithmetic over the trust region intersected with
  the original variable bounds. Infeasibility and time limits without an
  incumbent return direction=None. A feasible incumbent is not an optimality
  or stationarity certificate; check status and objective bound.
  """
  import mosek

  nominal = np.asarray(nominal, dtype=float)
  pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
  n, m = nlp.num_vars, nlp.num_constraints
  radii = np.broadcast_to(np.asarray(rho, dtype=float), (n,))
  if nominal.shape != (n,) or not np.isfinite(nominal).all():
    raise ValueError('Nominal must be a finite vector of length num_vars.')
  if not np.isfinite(radii).all() or np.any(radii <= 0):
    raise ValueError('Trust-region radii must be finite and positive.')
  if (np.any(pairs < 0) or np.any(pairs[:, 0] >= n)
      or np.any(pairs[:, 1] >= m)):
    raise ValueError('Complementarity indices out of bounds.')
  cols, rows = pairs.T
  vlb, vub = nlp.var_bounds
  clb, cub = nlp.constraint_bounds
  if np.any(vlb[cols] < 0) or np.any(clb[rows] != 0) or np.any(np.isfinite(cub[rows])):
    raise ValueError('Pairs require nonnegative variables and c[row] >= 0 rows.')
  lower = np.maximum(-radii, vlb - nominal)
  upper = np.minimum(radii, vub - nominal)
  if np.any(lower > upper):
    return LPCCResult(None, None, None, None, 'infeasible_box', '')
  c = np.asarray(nlp.constraints(nominal))
  if not np.isfinite(c).all():
    raise ValueError('Nonfinite constraint values at the nominal point.')
  indices = np.asarray(nlp.jacobian_structure(), dtype=int).reshape(-1, 2)
  J = sparse.coo_matrix((nlp.jacobian_entries(nominal), indices.T),
                        shape=(m, n)).tocsr()
  J.eliminate_zeros()
  beta_jac = J[rows]
  # max(a + A*d) over lower <= d <= upper, with every bound finite.
  mb = np.maximum(0, c[rows] + beta_jac.maximum(0) @ upper
                  + beta_jac.minimum(0) @ lower)
  ma = np.maximum(0, nominal[cols] + upper[cols])
  p = len(pairs)
  alpha_jac = sparse.coo_matrix((np.ones(p), (np.arange(p), cols)),
                                shape=(p, n)).tocsr()
  A = sparse.vstack([
      sparse.hstack([J, sparse.csr_matrix((m, p))]),
      sparse.hstack([alpha_jac, -sparse.diags(ma)]),
      sparse.hstack([beta_jac, sparse.diags(mb)]),
  ], format='coo')
  lb = np.r_[clb-c, np.full(2*p, -np.inf)]
  ub = np.r_[cub-c, -nominal[cols], mb-c[rows]]
  dlb, dub = np.r_[lower, np.zeros(p)], np.r_[upper, np.ones(p)]
  cost = np.r_[nlp.gradient(nominal), np.zeros(p)]
  if not (np.isfinite(A.data).all() and np.isfinite(cost).all()):
    raise ValueError('Nonfinite linearization; check the collision chart.')
  with mosek.Task() as task:
    if verbose:
      task.set_Stream(mosek.streamtype.log, sys.stdout.write)
    task.appendvars(n+p)
    task.appendcons(m+2*p)
    task.putvarboundslice(0, n+p, _bound_keys(mosek, dlb, dub),
                         np.where(np.isfinite(dlb), dlb, 0),
                         np.where(np.isfinite(dub), dub, 0))
    task.putconboundslice(0, m+2*p, _bound_keys(mosek, lb, ub),
                         np.where(np.isfinite(lb), lb, 0),
                         np.where(np.isfinite(ub), ub, 0))
    task.putaijlist(A.row, A.col, A.data)
    task.putclist(np.arange(n+p, dtype=np.int32), cost)
    task.putvartypelist(np.arange(n, n+p, dtype=np.int32), [mosek.variabletype.type_int]*p)
    task.putobjsense(mosek.objsense.minimize)
    task.putdouparam(mosek.dparam.mio_max_time, time_limit)
    task.putdouparam(mosek.dparam.mio_tol_rel_gap, relative_gap)
    task.putdouparam(mosek.dparam.mio_tol_feas, 1e-9)
    task.putdouparam(mosek.dparam.mio_tol_abs_relax_int, 1e-9)
    task.putintparam(mosek.iparam.num_threads, 1)
    # Avoid eliminations of nearly dependent shooting rows. Always assess
    # the returned solution against the original unscaled linearization.
    task.putintparam(mosek.iparam.presolve_use, mosek.presolvemode.off)
    termination = task.optimize()
    soltype = mosek.soltype.itg
    status = task.getsolsta(soltype)
    if status not in (mosek.solsta.integer_optimal, mosek.solsta.prim_feas):
      return LPCCResult(None, None, None, None, str(status), str(termination))
    solution = np.asarray(task.getxx(soltype))
    d = solution[:n]
    alpha, beta = nominal[cols]+d[cols], c[rows]+beta_jac @ d
    ordinary = c + J @ d
    residuals = dict(constraint_lower=float(np.max(clb-ordinary, initial=0)),
                     constraint_upper=float(np.max(ordinary-cub, initial=0)),
                     variable_lower=float(np.max(lower-d, initial=0)),
                     variable_upper=float(np.max(d-upper, initial=0)),
                     complementarity=float(np.max(
                         np.abs(np.minimum(alpha, beta)), initial=0)))
    violation = max(residuals.values())
    valid = violation <= 1e-6
    return LPCCResult(d if valid else None, solution[n:] > .5 if valid else None,
                      float(cost @ solution),
                      task.getdouinf(mosek.dinfitem.mio_obj_bound),
                      str(status) if valid else 'invalid_solution:'+str(status),
                      str(termination), alpha, beta, float(violation), residuals)


def solve_branch(nlp, initial, pairs, active, *, max_iter=500, tol=1e-8,
                 verbose=False, exact_hessian=True, feasibility_tol=1e-7):
  """Polish proposed modes against the original nonlinear model with IPOPT.

  Active pairs impose beta=0; inactive pairs fix gamma=0. Both factors stay
  nonnegative. The caller must independently check MPCC feasibility and cost
  before accepting this result. No trust region constrains the branch NLP.
  The best iterate satisfying branch constraints to feasibility_tol is retained even if
  IPOPT later fails; status still describes IPOPT's termination. Multipliers
  are omitted when an earlier feasible iterate is returned.
  """
  import cyipopt

  vlb, vub = (np.array(a, copy=True) for a in nlp.var_bounds)
  clb, cub = (np.array(a, copy=True) for a in nlp.constraint_bounds)
  cols, rows = np.asarray(pairs, dtype=int).reshape(-1, 2).T
  active = np.asarray(active, dtype=bool)
  cub[rows[active]] = clb[rows[active]] = 0
  vlb[cols[~active]] = vub[cols[~active]] = 0
  best = None
  best_objective = np.inf

  def remember_feasible(z):
    nonlocal best, best_objective
    c = nlp.constraints(z)
    if not np.isfinite(z).all() or not np.isfinite(c).all():
      return
    violation = max(0., np.max(clb-c, initial=0), np.max(c-cub, initial=0),
                    np.max(vlb-z, initial=0), np.max(z-vub, initial=0))
    if violation <= feasibility_tol:
      objective = nlp.objective(z)
      if objective < best_objective:
        best, best_objective = z.copy(), objective

  class Callbacks:
    objective = staticmethod(nlp.objective)
    gradient = staticmethod(nlp.gradient)
    constraints = staticmethod(nlp.constraints)
    jacobian = staticmethod(nlp.jacobian_entries)

    def jacobianstructure(self):
      return np.asarray(nlp.jacobian_structure()).T

    def intermediate(self, *args):
      current = problem.get_current_iterate(scaled=False)
      if current is not None:
        remember_feasible(np.asarray(current['x']))
      return True

    if exact_hessian and hasattr(nlp, 'hessian_entries'):
      def hessianstructure(self):
        return np.asarray(nlp.hessian_structure()).T

      def hessian(self, z, multipliers, objective_factor):
        return nlp.hessian_entries(z, multipliers, objective_factor)

  problem = cyipopt.Problem(n=nlp.num_vars, m=nlp.num_constraints,
                            problem_obj=Callbacks(), lb=vlb, ub=vub,
                            cl=clb, cu=cub)
  if not exact_hessian or not hasattr(nlp, 'hessian_entries'):
    problem.add_option('hessian_approximation', 'limited-memory')
  problem.add_option('max_iter', max_iter)
  problem.add_option('tol', tol)
  problem.add_option('constr_viol_tol', tol)
  problem.add_option('bound_relax_factor', 0.)
  problem.add_option('mu_strategy', 'adaptive')
  problem.add_option('print_level', 5 if verbose else 0)
  try:
    initial = np.clip(initial, vlb, vub)
    remember_feasible(initial)
    solution, info = problem.solve(initial)
    remember_feasible(solution)
    if best is not None:
      if not np.array_equal(best, solution):
        for key in ('mult_g', 'mult_x_L', 'mult_x_U'):
          info.pop(key, None)
      info['returned_best_feasible'] = True
      info['obj_val'] = best_objective
      info['x'] = best
      return best, info
    info['returned_best_feasible'] = False
    return solution, info
  finally:
    problem.close()
