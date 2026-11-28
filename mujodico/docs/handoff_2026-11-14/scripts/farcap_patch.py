"""import this module to bound the far field of the smoothed Hunt-Crossley law (no velocity terms when phi0 > 0)."""
import jax.numpy as jp
from mujodico.mjx._src import solver_sap_util as U
_orig, _orig_g = U.hunt_crossley_normal_impulse, U.hunt_crossley_normal_impulse_grad
def hc_farcap(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step=True):
    tau = jp.where(contact_smoothing > 0, 1.0 * dt, 0.0); ts = (dt + tau) if next_step else tau
    eps1 = jp.sqrt(4 * contact_smoothing * ts / (k * dt))
    return jp.where(phi0 > 0, dt * k * U.reciprocal_approx_relu(-phi0, eps1), _orig(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step))
def hc_farcap_g(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step=True):
    return jp.where(phi0 > 0, 0.0, _orig_g(vn, phi0, dt, k, d, contact_smoothing, bounce_speed_tol, next_step))
U.hunt_crossley_normal_impulse, U.hunt_crossley_normal_impulse_grad = hc_farcap, hc_farcap_g
