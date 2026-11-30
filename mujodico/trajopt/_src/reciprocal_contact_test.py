"""The MPCC must preserve SAP's reciprocal smoothing, including its tail."""
import unittest

import jax
import jax.numpy as jp
import numpy as np

from mujodico.mjx._src import solver_sap_util
from mujodico.trajopt._src.reciprocal_contact import (
    reciprocal_mpcc_residual, reciprocal_contact_transcription,
)


class ReciprocalContactTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    jax.config.update('jax_enable_x64', True)

  def test_exact_piecewise_factorization(self):
    epsilon = jp.array([1e-4, .001, .2])[:, None]
    s = epsilon*jp.array([-10., -1., 0., .25, .5, .75, 2.])[None, :]
    a = jp.maximum(s-epsilon/2, 0.)
    r = solver_sap_util.reciprocal_approx_relu(s, epsilon)
    equality, beta = reciprocal_mpcc_residual(s, epsilon, a, r)
    np.testing.assert_allclose(equality, 0., atol=2e-16)
    np.testing.assert_allclose(a*beta, 0., atol=1e-16)
    self.assertTrue(np.all(r > 0))
    self.assertTrue(np.all(beta >= -1e-16))

  def test_undamped_retains_reciprocal_tail_and_matches_kelvin_voigt(self):
    phi, vn, dt, k, kappa = .001, .03, .05, 1200., 2e-5
    gap = phi+dt*vn
    epsilon = np.sqrt(4*kappa/k)
    gamma = dt*k*solver_sap_util.reciprocal_approx_relu(-gap, epsilon)
    expected = solver_sap_util.kelvin_voigt_normal_impulse(
        vn, phi, dt, k, 0., kappa)
    self.assertGreater(float(gamma), 0.)
    self.assertAlmostEqual(float(gamma), float(expected), places=13)

  def test_hunt_crossley_matches_original_lifted_contact_solve(self):
    from mujodico import trajopt
    from mujodico.examples.tasks.push_box_2d import PushBox2d
    from mujodico.examples.methods.transcriptions import _scaled_contact_model
    task = PushBox2d(0)
    model = _scaled_contact_model(task, .001)
    # Test the constitutive root, rather than the finite-tolerance inner solve.
    model.opt.tolerance = 1e-10
    original, force_eq, _, _ = trajopt.lifted_shooting_transcription(
        model, task.u_bounds, planar_normal=task.planar_normal)
    trans = reciprocal_contact_transcription(model, task.u_bounds,
                                             planar_normal=task.planar_normal)

    def evaluate(x, u):
      force = -force_eq(x, jp.r_[u, jp.zeros(1)])
      xn = original(x, jp.r_[u, force])
      w = trans.initialize(x, u, force*model.opt.timestep, xn)
      return (trans.dynamics(x, w)-xn, trans.equality(x, w, xn),
              trans.beta(x, w, xn), w)

    x = jp.array([.18, 0., 0., 0., 0., 0., 0., 0., 0., 0.])
    dynamics, equality, beta, w = jax.jit(evaluate)(x, jp.array([-.1, 0.]))
    np.testing.assert_allclose(dynamics, 0., atol=1e-10)
    np.testing.assert_allclose(equality, 0., atol=2e-6)
    np.testing.assert_allclose(w[3:5]*beta, 0., atol=1e-12)
    self.assertEqual(trans.nbranches, 2)


if __name__ == '__main__':
  unittest.main()
