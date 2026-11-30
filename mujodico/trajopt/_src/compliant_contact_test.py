"""Impulse units, compliance and geometry derivatives for the LMS MPCC."""
import unittest

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from mujodico.trajopt._src.transcriptions import compliant_contact_transcription


class CompliantContactTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    jax.config.update('jax_enable_x64', True)

  def test_impulse_units_and_single_pair_law(self):
    model = mujoco.MjModel.from_xml_string('''
      <mujoco><option timestep="0.05" gravity="0 0 0"/>
      <default><geom condim="1"/></default><worldbody>
      <body><joint type="slide" axis="1 0 0"/>
      <geom type="sphere" size=".1" mass="1"/></body>
      <body pos=".3 0 0"><joint type="slide" axis="1 0 0"/>
      <geom type="sphere" size=".1" mass="2"/></body>
      </worldbody></mujoco>''')
    dynamics, beta, _, bounds = compliant_contact_transcription(
        model, planar_normal=(0, 0, 1))
    x, gamma = jp.zeros(4), jp.array([.2])
    xn = jax.jit(dynamics)(x, gamma)
    # A supplied impulse .2 N*s changes the velocities by -.2/1, +.2/2.
    np.testing.assert_allclose(xn[2:], [-.2, .1], atol=1e-10)
    h = float(beta(x, jp.zeros(1), xn)[0])
    K = .05*100/(.95**2*.1**2)  # REFSAFE: timeconst >= 2*dt
    self.assertAlmostEqual(float(beta(x, gamma, xn)[0]), h+.2/K)
    # Negative predicted gap selects a unique positive impulse branch.
    penetrated = jp.array([.15, 0., 0., 0.])
    h = float(beta(penetrated, jp.zeros(1), jp.zeros(4))[0])
    self.assertLess(h, 0)
    np.testing.assert_allclose(beta(penetrated, jp.array([-K*h]), jp.zeros(4)), 0., atol=1e-12)
    np.testing.assert_array_equal(bounds[0], [0.])

  def test_box_gap_derivative_includes_rotation_of_contact_jacobian(self):
    from mujodico.examples.tasks.push_box_2d import PushBox2d
    task = PushBox2d(0)
    _, beta, _, _ = compliant_contact_transcription(
        task.model, task.u_bounds, planar_normal=task.planar_normal)
    # Outside a face, away from the box's nonsmooth feature boundaries.
    x = jp.array([.12, -.18, 0., 0., .3, 0., 0., 0., 0., 0.])
    xn = x.at[5:].set(jp.array([.3, -.2, -.1, .4, .8]))
    w = jp.array([.1, -.1, .2])
    direction = jp.array([0., 0., 0., 0., 1., 0., 0., 0., 0., 0.])
    derivative = float((jax.jacfwd(beta, 0)(x, w, xn) @ direction)[0])
    eps = 1e-6
    finite = float(((beta(x+eps*direction, w, xn)-beta(x-eps*direction, w, xn))/(2*eps))[0])
    self.assertAlmostEqual(derivative, finite, places=7)
    static = xn.at[5:].set(0.)
    phi_only = float((jax.jacfwd(beta, 0)(x, w, static) @ direction)[0])
    self.assertGreater(abs(derivative-phi_only), 1e-4)


if __name__ == '__main__':
  unittest.main()
