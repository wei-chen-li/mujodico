"""Object viscosity (HANDOFF_model_homotopy.md section 5).

For every free-joint object, damping on its six dofs:  b_lin = beta m / dt,  b_rot_i = beta I_i / dt.
With the implicit(fast) integrator a free body keeps the fraction 1 / (1 + beta) of its velocity per step.

damp_model(mjmodel, beta)   copy of an MjModel with that damping (used by the Visc task variants, E-B1: true law viscous too)
apply()                     planning-only viscosity (E-B2): wraps trajopt.lifted_shooting_transcription so that models
                            built with far_field_margin >= 0 (planning; LMS_KW sets 0.01) carry VISC_BETA, and judge models
                            (far_field_margin None -> -1: truem, sim_true) carry VISC_BETAJ (default 0).  Same marker as
                            round_patch; step1 and step2 of one transcription share the damped model.
Requires IPPAS_EXPORT=''.  Apply AFTER fulllaw_patch (it wraps whatever transcription is installed)."""
import os
import numpy as np
import mujoco


def free_dofs(m):
  """[(dof_adr, body)] of every free joint."""
  return [(int(m.jnt_dofadr[j]), int(m.jnt_bodyid[j])) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]


def damp_model(mjmodel, beta):
  m = _copy(mjmodel)
  if beta <= 0:
    return m
  dt = float(m.opt.timestep)
  ax = os.environ.get('VISC_AXES', 'xyzXYZ')   # 2026-11-26: damped free-joint dofs (x y z translation, X Y Z rotation); default all
  for da, b in free_dofs(m):
    mass = float(m.body_mass[b]); I = np.asarray(m.body_inertia[b], float)
    for i, c in enumerate('xyz'):
      if c in ax: m.dof_damping[da + i] = beta * mass / dt
    for i, c in enumerate('XYZ'):
      if c in ax: m.dof_damping[da + 3 + i] = beta * I[i] / dt
  return m


def _copy(mjmodel):
  import copy
  return copy.deepcopy(mjmodel)


def _env():
  return dict(beta=float(os.environ.get('VISC_BETA', '0') or 0), betaj=float(os.environ.get('VISC_BETAJ', '0') or 0))


def apply():
  from mujodico import trajopt
  from mujodico.trajopt._src import transcriptions as _tr
  cur = trajopt.lifted_shooting_transcription
  if getattr(cur, '_visc_cfg', None) is not None:
    return
  assert os.environ.get('IPPAS_EXPORT', None) == '', 'visc_patch needs IPPAS_EXPORT=""'
  cfg = _env()

  def lifted_shooting_transcription(mjmodel, *a, **k):
    ffm = k.get('far_field_margin', None)
    beta = cfg['beta'] if (ffm is not None and ffm >= 0) else cfg['betaj']
    if ffm is not None and ffm >= 0 and os.environ.get('ROUND_SPLIT') == '1' and round((ffm - round(ffm, 6)) * 1e9) == 1:
      beta = 0.0   # 2026-11-26: with the phase split, the LFDDP / LPEC planning model (+1e-9 marker) is undamped (IP only)
    if beta > 0:
      mjmodel = damp_model(mjmodel, beta)
    return cur(mjmodel, *a, **k)

  lifted_shooting_transcription._visc_cfg = cfg
  trajopt.lifted_shooting_transcription = lifted_shooting_transcription
  _tr.lifted_shooting_transcription = lifted_shooting_transcription
  print('visc patch:', {'VISC_' + a.upper(): v for a, v in cfg.items()}, flush=True)
