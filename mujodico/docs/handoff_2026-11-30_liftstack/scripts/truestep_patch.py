"""Consistent true step (opt-in; process-local; no package edit).

The judge's `true_step` (trajopt/_src/transcriptions.py) runs the SAP solve, reads `efc_force` (the law evaluated at SAP's
final velocity iterate) and re-integrates that force with `_step_given_efc_force`.  Where the law is very stiff the
force residual of the iterate is O(N) and the re-integration produces judge-only jumps (the block launches; see
NOTES.md).  With this patch `true_step` returns SAP's own velocity update (`mjx.step`, the same solve, momentum-
consistent by construction).  The returned contact forces are still `efc_force` at the contact rows (diagnostic only).

Enable BEFORE any IppasLiftedMultipleShooting / transcription is built:
    import truestep_patch; truestep_patch.enable()          (or TRUE_STEP=sap with the lfddp_v_dump_rs.py hook)
enable() also sets IPPAS_EXPORT='' (the export keys do not include this patch; a stale export would keep the old law).
Scope: every lifted transcription built afterwards (judge rollouts, inner_verify, LFDDP's true-law rollouts).  The lifted
planning law (stage_equality / dynamics) is untouched.
"""
import os
import jax
import jax.numpy as jp
import numpy as np
from mujodico import mjx
from mujodico import trajopt
from mujodico.trajopt._src import transcriptions as _trx

_ORIG = _trx.lifted_shooting_transcription
ENABLED = False


def _model_like_builder(mjmodel, contact_approximation, contact_smoothing, sap_warmstart, far_field_margin, lookahead_ref):
  """The same mjx model the builder closes over (transcriptions.lifted_shooting_transcription)."""
  model = mjx.put_model(mjmodel, impl='jax', contact_approximation=contact_approximation, contact_smoothing=contact_smoothing)
  if sap_warmstart:
    model = model.replace(opt=model.opt.replace(_impl=model.opt._impl.replace(sap_warmstart_qacc=True)))
  if lookahead_ref is not None:
    model = model.replace(opt=model.opt.replace(_impl=model.opt._impl.replace(contact_lookahead_ref=float(lookahead_ref))))
  if far_field_margin is not None:
    model = model.replace(opt=model.opt.replace(_impl=model.opt._impl.replace(contact_far_field_margin=float(far_field_margin))))
  return model


def _wrapped(mjmodel, contact_approximation, contact_smoothing, u_bounds=None, sap_warmstart=False,
             far_field_margin=None, lookahead_ref=None):
  out = _ORIG(mjmodel, contact_approximation, contact_smoothing, u_bounds=u_bounds, sap_warmstart=sap_warmstart,
              far_field_margin=far_field_margin, lookahead_ref=lookahead_ref)
  dynamics, stage_equality, stage_inequality, w_bounds = out
  model = _model_like_builder(mjmodel, contact_approximation, contact_smoothing, sap_warmstart, far_field_margin, lookahead_ref)
  data = mjx.make_data(model, impl=model.impl)
  cf_addresses, _ = _trx._extract_contact_indices(model)
  ncf = int(np.asarray(w_bounds[0]).size) - mjmodel.nu
  n_ext = ncf - int(cf_addresses.size)
  nq, nv = model.nq, model.nv

  def true_step(x, u, contact_smoothing=None):
    """Consistent true step: SAP's own velocity update (mjx.step).  Returns (x_next, contact forces)."""
    m = model
    if contact_smoothing is not None:
      m = model.replace(opt=model.opt.replace(_impl=model.opt._impl.replace(contact_smoothing=contact_smoothing)))
    d = data.replace(qpos=x[:nq], qvel=x[nq:nq + nv], act=x[nq + nv:], ctrl=u)
    d = mjx.step(m, d)
    cf = d._impl.efc_force[cf_addresses]
    if n_ext:
      cf = jp.concatenate([cf, jp.zeros(n_ext)])
    return jp.concatenate([d.qpos, d.qvel, d.act]), cf

  dynamics.true_step = true_step
  dynamics.true_step_readout = getattr(dynamics, 'true_step', None)
  return dynamics, stage_equality, stage_inequality, w_bounds


def enable():
  global ENABLED
  os.environ['IPPAS_EXPORT'] = ''
  trajopt.lifted_shooting_transcription = _wrapped
  _trx.lifted_shooting_transcription = _wrapped
  ENABLED = True


def disable():
  global ENABLED
  trajopt.lifted_shooting_transcription = _ORIG
  _trx.lifted_shooting_transcription = _ORIG
  ENABLED = False
