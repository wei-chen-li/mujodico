"""Small LPCCs checked against explicit branch enumeration (MOSEK optional)."""
import importlib.util
import itertools
import unittest

import numpy as np
from scipy.optimize import linprog

from mujodico.trajopt._src.mosek_lpcc import solve_lpcc, solve_branch


class AffineModel:
  def __init__(self, A, offset, cost, vlb, vub, clb, cub):
    self.A, self.offset, self.cost = map(np.asarray, (A, offset, cost))
    self.var_bounds = tuple(map(np.asarray, (vlb, vub)))
    self.constraint_bounds = tuple(map(np.asarray, (clb, cub)))
    self.num_constraints, self.num_vars = self.A.shape

  def constraints(self, z):
    return self.A @ z + self.offset

  def gradient(self, z):
    return self.cost

  def objective(self, z):
    return float(self.cost @ z)

  def jacobian_structure(self):
    return list(itertools.product(range(self.num_constraints), range(self.num_vars)))

  def jacobian_entries(self, z):
    return self.A.ravel()


@unittest.skipUnless(importlib.util.find_spec('mosek'), 'Requires MOSEK and license')
class FullLPCCTest(unittest.TestCase):
  def model(self, cap=np.inf):
    # gamma+x=1; beta=x; an ordinary inequality x<=cap.
    return AffineModel([[1., 1.], [0., 1.], [0., -1.]], [0., 0., cap],
                       [0., -1.], [0., -2.], [2., 2.],
                       [1., 0., 0.], [1., np.inf, np.inf])

  def test_infeasible_nominal_keeps_affine_offsets(self):
    result = solve_lpcc(self.model(2.), np.array([0., 0.]), [(0, 1)], 1.)
    np.testing.assert_allclose(result.direction, [0., 1.], atol=1e-8)
    self.assertFalse(result.active[0])
    self.assertAlmostEqual(result.objective, -1.)
    self.assertLess(result.violation, 1e-8)
    self.assertAlmostEqual(result.bound, result.objective)

  def test_inactive_ordinary_inequality_is_retained(self):
    z = np.array([.5, .5])
    result = solve_lpcc(self.model(.8), z, [(0, 1)], .6)
    np.testing.assert_allclose(z+result.direction, [1., 0.], atol=1e-8)
    self.assertTrue(result.active[0])

  def test_small_radius_infeasible(self):
    result = solve_lpcc(self.model(2.), np.array([.5, .5]), [(0, 1)], .1)
    self.assertIsNone(result.direction)

  def test_vector_radius_and_negative_beta_nominal(self):
    z = np.array([.2, -.2])
    result = solve_lpcc(self.model(2.), z, [(0, 1)], [.9, .3])
    np.testing.assert_allclose(z+result.direction, [1., 0.], atol=1e-8)

  def test_matches_enumeration_with_two_coupled_pairs(self):
    # beta1=x+.2*gamma2, beta2=1-x+.1*gamma1, sum gamma<=1.4.
    model = AffineModel(
        [[0., .2, 1.], [.1, 0., -1.], [-1., -1., 0.]],
        [0., 1., 1.4], [-.8, -1., .2], [0., 0., -2.], [2., 2., 2.],
        [0., 0., 0.], [np.inf]*3)
    z, radius = np.array([.2, .1, .4]), np.array([1.2, 1.1, 1.4])
    result = solve_lpcc(model, z, [(0, 0), (1, 1)], radius)
    lb, ub = model.var_bounds
    bounds = list(zip(np.maximum(lb, z-radius), np.minimum(ub, z+radius)))
    best = np.inf
    for mode in itertools.product([False, True], repeat=2):
      equalities, rhs = [], []
      for i, active in enumerate(mode):
        equalities.append(model.A[i] if active else np.eye(3)[i])
        rhs.append(-model.offset[i] if active else 0.)
      r = linprog(model.cost, A_ub=-model.A, b_ub=model.offset,
                  A_eq=equalities, b_eq=rhs, bounds=bounds, method='highs')
      if r.success:
        best = min(best, r.fun-model.objective(z))
    self.assertAlmostEqual(result.objective, best, places=7)

  @unittest.skipUnless(importlib.util.find_spec('cyipopt'), 'Requires IPOPT')
  def test_branch_uses_original_nonlinear_constraints(self):
    model = self.model(2.)
    original = model.constraints
    model.constraints = lambda z: original(z)+np.array([z[1]**2, 0., 0.])
    model.jacobian_entries = lambda z: np.array([
        1., 1.+2*z[1], 0., 1., 0., -1.])
    candidate, info = solve_branch(model, np.array([0., .8]), [(0, 1)], [False])
    self.assertLess(abs(model.constraints(candidate)[0]-1), 1e-8)
    self.assertAlmostEqual(candidate[1], (np.sqrt(5)-1)/2, places=7)


if __name__ == '__main__':
  unittest.main()
