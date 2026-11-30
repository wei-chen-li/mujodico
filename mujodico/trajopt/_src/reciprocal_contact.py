"""Exact MPCC lifting of SAP's reciprocal-smoothed normal contact law."""
from dataclasses import dataclass

import jax.numpy as jp
import numpy as np

from mujodico import mjx
from mujodico.mjx._src import solver_sap_util, support
from mujodico.mjx._src.solver_sap import (
    _STIFFNESS_SCALE, _HUNT_CROSSLEY_DAMPING_SCALE,
    _HUNT_CROSSLEY_BOUNCE_SPEED_TOL,
)
from mujodico.trajopt._src.transcriptions import (
    _Contact, _check_u_bounds, _extract_contact_indices, _make_transcription_data,
    _put_optimization_model, _step_given_efc_force,
)


def reciprocal_mpcc_residual(s, epsilon, a, r):
  """r=reciprocal_relu(s,epsilon), using 0<=a perp b=a-s+epsilon/2>=0.

  The polynomial equality (r-a)*(1+b/l)-l=0, l=epsilon/2, avoids divisions
  by an iterate-dependent denominator during infeasible NLP line searches.
  It is equivalent to r=a+l*l/(b+l) at feasible points. epsilon must be >0.
  These complementarity branches select smoothing regions, not force/no-force.
  """
  half = .5*epsilon
  b = a-s+half
  return (r-a)*(1.+b/half)-half, b


@dataclass(frozen=True)
class ReciprocalContactTranscription:
  dynamics: object
  equality: object
  beta: object
  initialize: object
  impulse: object
  terms: object
  w_bounds: tuple
  ncontacts: int
  nbranches: int


def reciprocal_contact_transcription(mjmodel, u_bounds=None, *,
                                     contact_law='hunt-crossley',
                                     planar_normal=None, reference_state=None):
  """Lift reciprocal-smoothed frictionless HC or undamped contact exactly.

  Positive XML contact_smoothing is preserved. HC reproduces SAP's two
  reciprocal factors, damping coefficient, bounce tolerance and prediction
  time scale. 'undamped' uses dt*k*reciprocal_relu(-phi-dt*vn, sqrt(4*kappa/k)),
  equivalently Kelvin--Voigt with tau=0, preserving reciprocal smoothing.
  Body/actuator damping is unchanged in either case.

  w=[u,gamma,a,r], where gamma is impulse, a contains nonnegative branch
  auxiliaries, and r contains the reciprocal function values. Each a is
  complementary to the corresponding beta row. No force-gap pair is imposed.
  """
  if contact_law not in ('hunt-crossley', 'undamped'):
    raise ValueError('Expected hunt-crossley or undamped contact law.')
  model = support._with_contact_config(
      _put_optimization_model(mjmodel, impl='jax'), approximation='hunt-crossley')
  kappa = float(support.contact_smoothing(mjmodel))
  if not np.isfinite(kappa) or kappa <= 0:
    raise ValueError('Reciprocal contact MPCC requires positive contact_smoothing.')
  data = _make_transcription_data(model, planar_normal, reference_state)
  addresses, contacts = _extract_contact_indices(model, data)
  if not contacts or any(c.type != _Contact.Type.FRICTIONLESS for c in contacts):
    raise ValueError('Reciprocal contact MPCC requires frictionless contacts.')
  allowed = np.isin(np.asarray(data._impl.efc_type), [
      mjx.ConstraintType.CONTACT_FRICTIONLESS, mjx.ConstraintType.LIMIT_JOINT])
  if not allowed.all():
    raise ValueError('Other non-contact constraints are unsupported.')
  stiffness = np.asarray(data._impl.efc_k[addresses])
  if not np.isfinite(stiffness).all() or np.any(stiffness <= 0):
    raise ValueError('Positive normal stiffness is required.')
  damping = np.asarray(data._impl.efc_b[addresses])
  if contact_law == 'hunt-crossley' and (
      not np.isfinite(damping).all() or np.any(damping <= 0)):
    raise ValueError('Positive Hunt--Crossley damping is required.')
  nu, nc, dt = model.nu, len(addresses), model.opt.timestep
  nf = 2 if contact_law == 'hunt-crossley' else 1
  nb = nc*nf

  def terms(x, xn):
    d = data.replace(qpos=x[:model.nq], qvel=x[model.nq:model.nq+model.nv],
                     act=x[model.nq+model.nv:])
    d = mjx.fwd_position(model, d)
    phi = d._impl.efc_pos[addresses]
    vn = d._impl.efc_J[addresses] @ xn[model.nq:model.nq+model.nv]
    k = _STIFFNESS_SCALE*d._impl.efc_k[addresses]
    if contact_law == 'hunt-crossley':
      damping = _HUNT_CROSSLEY_DAMPING_SCALE*d._impl.efc_b[addresses]
      time_scale = 2*dt  # SAP uses tau=dt when kappa>0.
      s = jp.stack([-phi-time_scale*vn, 1./damping-vn], axis=1)
      eps = jp.stack([jp.sqrt(4*kappa*time_scale/(k*dt)),
                      jp.full(nc, _HUNT_CROSSLEY_BOUNCE_SPEED_TOL)], axis=1)
      coefficient = dt*k*damping
    else:
      s = (-phi-dt*vn)[:, None]
      eps = jp.sqrt(4*kappa/k)[:, None]
      coefficient = dt*k
    return s, eps, coefficient

  def unpack(w):
    gamma = w[nu:nu+nc]
    a = w[nu+nc:nu+nc+nb].reshape(nc, nf)
    r = w[nu+nc+nb:].reshape(nc, nf)
    return gamma, a, r

  def dynamics(x, w):
    force = jp.zeros(data._impl.nefc).at[addresses].set(w[nu:nu+nc]/dt)
    return _step_given_efc_force(model, data, x, w[:nu], force)

  def equality(x, w, xn):
    gamma, a, r = unpack(w)
    s, eps, coefficient = terms(x, xn)
    residual, _ = reciprocal_mpcc_residual(s, eps, a, r)
    return jp.concatenate([residual.ravel(), gamma-coefficient*jp.prod(r, axis=1)])

  def beta(x, w, xn):
    _, a, r = unpack(w)
    s, eps, _ = terms(x, xn)
    _, b = reciprocal_mpcc_residual(s, eps, a, r)
    return b.ravel()

  def initialize(x, u, gamma, xn):
    s, eps, _ = terms(x, xn)
    a = jp.maximum(s-.5*eps, 0.)
    r = solver_sap_util.reciprocal_approx_relu(s, eps)
    return jp.concatenate([u, gamma, a.ravel(), r.ravel()])

  def impulse(x, xn):
    s, eps, coefficient = terms(x, xn)
    return coefficient*jp.prod(solver_sap_util.reciprocal_approx_relu(s, eps), axis=1)

  ulb, uub = _check_u_bounds(u_bounds, nu)
  bounds = (np.r_[ulb, np.zeros(nc+2*nb)],
            np.r_[uub, np.full(nc+2*nb, np.inf)])
  return ReciprocalContactTranscription(dynamics, equality, beta, initialize,
                                        impulse, terms, bounds, nc, nb)
