"""Scaled inertia correction for the lifted IP (2026-11-26, diagnostics of HANDOFF_curvature_and_patience.md section 15).

IP-PAS (as FATROP / IPOPT) convexifies an indefinite KKT system by adding delta_w * I to the primal Hessian of EVERY
primal variable in its raw units: states x_k (positions m, quaternions, angles rad, velocities m/s and rad/s) and
w_k = (u_k, cf_k) (controls, lifted contact forces in N).  In the first exploration delta_w is 100-200 on every iteration,
so the step is the minimiser of  g'd + delta_w/2 |d|^2  over the linearised constraints: a steepest-descent step in that
raw metric.  This patch replaces the identity by a diagonal metric:

    Dxx = delta_w * s_x,   Dxw = delta_w * s_w,   Dxf = delta_w * s_x

    s_x : REG_Q on qpos entries, REG_V on qvel entries
    s_w : REG_U on controls (times REG_ANG**2 on actuators of hinge joints: an angle step of 1 rad is costed like a
          translation of REG_ANG metres), REG_F on the lifted contact forces
All default to 1 (= the unpatched solver; apply() is then a no-op).  The restoration-phase proximal term (zeta) and the slack
regularisation are unchanged.  Nothing in the package is modified; needs IPPAS_EXPORT=''.
"""
import os
import numpy as np
import mujoco

_SC = {}   # (nx, nw) -> (s_x, s_w)


def _env(k, d=1.0):
  v = os.environ.get(k, '')
  return float(v) if v else d


def active():
  return any(_env(k) != 1.0 for k in ('REG_Q', 'REG_V', 'REG_U', 'REG_F', 'REG_ANG')) or _env('REG_ANGS', 0.0) > 0


def scales(m, nu, nw):
  nq, nv = m.nq, m.nv
  sx = np.concatenate([np.full(nq, _env('REG_Q')), np.full(nv, _env('REG_V'))])
  if _env('REG_ANGS', 0.0) > 0:   # consistent unit change for hinge joints: angle states (qpos, qvel) costed like REG_ANGS metres per rad
    La = _env('REG_ANGS', 0.0)
    for j in range(m.njnt):
      if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
        sx[int(m.jnt_qposadr[j])] *= La * La; sx[nq + int(m.jnt_dofadr[j])] *= La * La
  su = np.full(nu, _env('REG_U'))
  L = _env('REG_ANG')
  for i in range(min(nu, m.nu)):
    if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and m.jnt_type[m.actuator_trnid[i, 0]] == mujoco.mjtJoint.mjJNT_HINGE:
      su[i] *= L * L
  sw = np.concatenate([su, np.full(nw - nu, _env('REG_F'))])
  return sx, sw


def apply():
  if not active():
    return
  import jax.numpy as jnp
  from mujodico.trajopt._src.fatrop_ref import ippas
  from mujodico.examples.methods import ippas_lifted_multiple_shooting as ilms
  orig_init = ilms.IppasLiftedMultipleShooting.__init__
  orig_asm = ippas.IpPasSolver._assemble

  def __init__(self, task, *a, **kw):
    m = task.model
    nx = m.nq + m.nv + m.na
    # nw is known only after the transcription is built; register the scales for every nw this model can produce lazily
    _SC[('model', nx)] = (m, int(task.nu))
    orig_init(self, task, *a, **kw)

  def _assemble(self, it, lin, mode, refs, delta_w, dual_init):
    sys, red = orig_asm(self, it, lin, mode, refs, delta_w, dual_init)
    if dual_init:
      return sys, red
    key = (self.nx, self.nw)
    if key not in _SC:
      m, nu = _SC[('model', self.nx)]
      _SC[key] = scales(m, nu, self.nw)
      print('reg_patch: nx', self.nx, 'nw', self.nw, '| s_x', np.round(_SC[key][0], 6).tolist(),
            '| s_u', np.round(_SC[key][1][:nu], 6).tolist(), '| s_cf', _SC[key][1][-1], flush=True)
    sx, sw = (jnp.asarray(v, sys.Dxx.dtype) for v in _SC[key])
    dw = jnp.asarray(delta_w, sys.Dxx.dtype)
    sys = sys._replace(Dxx=sys.Dxx + dw * (sx - 1.0), Dxw=sys.Dxw + dw * (sw - 1.0), Dxf=sys.Dxf + dw * (sx - 1.0))
    return sys, red

  ilms.IppasLiftedMultipleShooting.__init__ = __init__
  ippas.IpPasSolver._assemble = _assemble
  print('reg_patch applied:', {k: _env(k) for k in ('REG_Q', 'REG_V', 'REG_U', 'REG_F', 'REG_ANG')}, 'REG_ANGS', _env('REG_ANGS', 0.0), flush=True)
