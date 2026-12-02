"""FRIC (HANDOFF_lifting_stack.md section 2.1, arm FRIC-TUBE): bounded friction redistribution in the lifted IP explorations.

Per robot-object PYRAMIDAL contact k (condim 3; edges e0 = n + mu t1, e1 = n - mu t1, e2 = n + mu t2, e3 = n - mu t2) the lifted
exploration gets r_k in R^2 (one per tangent axis).  The consistency row becomes
    cf_k - law_k(x, u) - T r_k = 0        (T moves force between opposite edges: e0 += r0, e1 -= r0, e2 += r1, e3 -= r1)
and two slack-backed inequalities per component bound it by the lifted load:
    rho * sum(cf_k) + floor - r_ki >= 0,   rho * sum(cf_k) + floor + r_ki >= 0   (floor = FRIC_FLOOR, default 1e-3 N).
rho = 0 forces r = 0 (today's problem).  No cost term.  w = [u, cf, r].

Scope: only the lifted-IP EXPLORATION models, i.e. transcriptions built with a far-field margin whose marker is not +1e-9
(the LFDDP model of ROUND_SPLIT) -- the true law (far_field_margin None) and LFDDP never see r.  The driver must slice the
contact forces as w[:, nu:nu+ncf] (staged copy lfddp_v_dump_fric.py, LFV=dumpfric).
Plumbing fixes done here (process-local; no package edit):
  * IpPasSolver(eq_identity_cols = arange(nu, nw)) -> arange(nu, nu + ncf) for FRIC transcriptions (condensation is generic in
    the remaining columns, which now include r);
  * IP starts given w = [u, cf] (width nu + ncf) are padded with r = 0 (Resumable.start, ExportedHomotopyIpPas.start,
    IpPasSolver.solve);
  * dynamics / stage_equality / stage_inequality accept w with or without r (r = 0 if absent).
env: FRIC_RHO (> 0 enables), FRIC_SCOPE = robot_object (default) | all (every pyramidal contact).
Enable BEFORE any IppasLiftedMultipleShooting is built (plfv_dump.py hook, after TGATE / TRUE_STEP).
"""
import os
import numpy as np
import jax
import jax.numpy as jp
import mujoco
from mujodico import mjx
from mujodico import trajopt
from mujodico.trajopt._src import transcriptions as _trx

RHO = 0.0
FLOOR = 1e-3    # N: |r| <= rho * load + FLOOR keeps an interior where the lifted load is ~0 (rho = 0 alone is degenerate for the IP)
FORCE = False   # test switch: add r even at rho = 0 (E1 exactness check)
SCOPE = 'robot_object'
_PREV = None
_REG = {}          # nw -> (nu, ncf, nr) of FRIC transcriptions (for the eq_identity_cols fix)
INFO = []          # one record per wrapped transcription (diagnostics)


def _marker(ffm):
  if ffm is None:
    return None
  return int(round((float(ffm) - round(float(ffm), 4)) * 1e9))


def _in_scope(far_field_margin):
  m = _marker(far_field_margin)
  return m is not None and m != 1


def _contact_records(model):
  """Contacts in the order of transcriptions._extract_contact_indices, with geoms."""
  data = jax.jit(mjx.fwd_position)(model, mjx.make_data(model, impl=model.impl))
  efc_type = np.asarray(data._impl.efc_type)
  ea = np.asarray(data._impl.contact.efc_address)
  dim = np.asarray(data._impl.contact.dim)
  geom = np.asarray(data._impl.contact.geom)
  cf_addresses = np.nonzero((efc_type == mjx.ConstraintType.CONTACT_FRICTIONLESS) |
                            (efc_type == mjx.ConstraintType.CONTACT_PYRAMIDAL) |
                            (efc_type == mjx.ConstraintType.CONTACT_ELLIPTIC))[0]
  out = []
  for i, e in enumerate(ea):
    t = efc_type[e]
    if t not in (mjx.ConstraintType.CONTACT_FRICTIONLESS, mjx.ConstraintType.CONTACT_PYRAMIDAL, mjx.ConstraintType.CONTACT_ELLIPTIC):
      continue
    out.append(dict(type=int(t), dim=int(dim[i]), cf_index=int(np.searchsorted(cf_addresses, e)), geom=(int(geom[i, 0]), int(geom[i, 1]))))
  return out


def _robot_object_mask(mjmodel, geoms):
  """True if one geom is on a free-joint body (object) and the other on a non-world, non-object body (robot)."""
  free_bodies = {int(mjmodel.jnt_bodyid[j]) for j in range(mjmodel.njnt) if mjmodel.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
  def is_obj(g):
    b = int(mjmodel.geom_bodyid[g])
    while b != 0:
      if b in free_bodies:
        return True
      b = int(mjmodel.body_parentid[b])
    return False
  def is_robot(g):
    b = int(mjmodel.geom_bodyid[g])
    return int(mjmodel.body_weldid[b]) != 0 and not is_obj(g)
  g0, g1 = geoms
  return (is_obj(g0) and is_robot(g1)) or (is_obj(g1) and is_robot(g0))


def _wrapped(mjmodel, contact_approximation, contact_smoothing, u_bounds=None, sap_warmstart=False,
             far_field_margin=None, lookahead_ref=None):
  out = _PREV(mjmodel, contact_approximation, contact_smoothing, u_bounds=u_bounds, sap_warmstart=sap_warmstart,
              far_field_margin=far_field_margin, lookahead_ref=lookahead_ref)
  if (RHO <= 0 and not FORCE) or not _in_scope(far_field_margin):
    return out
  dynamics0, eq0, ineq0, w_bounds0 = out
  nu = mjmodel.nu
  ncf = int(np.asarray(w_bounds0[0]).size) - nu
  model = mjx.put_model(mjmodel, impl='jax', contact_approximation=contact_approximation, contact_smoothing=contact_smoothing)
  recs = _contact_records(model)
  sel = [c for c in recs if c['type'] == int(mjx.ConstraintType.CONTACT_PYRAMIDAL) and c['dim'] == 3
         and (SCOPE == 'all' or _robot_object_mask(mjmodel, c['geom']))]
  if not sel:
    return out
  K = len(sel); nr = 2 * K
  idx = np.array([c['cf_index'] for c in sel], int)              # first edge of each selected contact (in cf)
  # T: (ncf, nr) map r -> cf correction
  T = np.zeros((ncf, nr))
  for k, i0 in enumerate(idx):
    T[i0, 2 * k] = 1.0; T[i0 + 1, 2 * k] = -1.0
    T[i0 + 2, 2 * k + 1] = 1.0; T[i0 + 3, 2 * k + 1] = -1.0
  Tj = jp.asarray(T)
  load_idx = jp.asarray(np.stack([idx, idx + 1, idx + 2, idx + 3], 1))   # (K, 4)
  rho = float(RHO); floor = float(FLOOR)

  def split(w):
    if w.shape[-1] == nu + ncf:
      return w, jp.zeros(nr, w.dtype)
    return w[:nu + ncf], w[nu + ncf:]

  def dynamics(x, w):
    return dynamics0(x, split(w)[0])
  for a in ('true_step', 'true_step_readout'):
    if hasattr(dynamics0, a):
      setattr(dynamics, a, getattr(dynamics0, a))
  dynamics.n_fric = nr

  def stage_equality(x, w, x_next=None, contact_smoothing=None):
    wc, r = split(w)
    return eq0(x, wc, x_next, contact_smoothing) - Tj @ r

  def stage_inequality(x, w):
    wc, r = split(w)
    cf = wc[nu:]
    load = jp.sum(cf[load_idx], axis=1)                            # (K,)
    lim = jp.repeat(rho * load + floor, 2)                          # (nr,)
    return jp.concatenate([ineq0(x, wc), lim - r, lim + r])

  lb = np.concatenate([np.asarray(w_bounds0[0], float), np.full(nr, -np.inf)])
  ub = np.concatenate([np.asarray(w_bounds0[1], float), np.full(nr, np.inf)])
  _REG[nu + ncf + nr] = (nu, ncf, nr)
  INFO.append(dict(ffm=far_field_margin, nu=nu, ncf=ncf, nr=nr, contacts=[c['geom'] for c in sel]))
  print(f'FRIC: rho {rho} on {K} contacts (nr {nr}), far-field margin {far_field_margin}', flush=True)
  return dynamics, stage_equality, stage_inequality, (lb, ub)


def _pad(w, nw):
  w = jp.asarray(w, jp.float64)
  if w.shape[-1] < nw:
    w = jp.concatenate([w, jp.zeros(w.shape[:-1] + (nw - w.shape[-1],), w.dtype)], -1)
  return w


def _patch_solvers():
  from mujodico.trajopt._src.fatrop_ref import ippas
  if getattr(ippas.IpPasSolver, '_fric_patched', False):
    return
  init0 = ippas.IpPasSolver.__init__
  def init(self, *a, **k):
    nw = k.get('nw'); cols = k.get('eq_identity_cols')
    if cols is not None and nw in _REG:
      nu, ncf, nr = _REG[nw]
      k['eq_identity_cols'] = np.arange(nu, nu + ncf)
    init0(self, *a, **k)
  ippas.IpPasSolver.__init__ = init
  solve0 = ippas.IpPasSolver.solve
  def solve(self, params, x_init, w_init, max_iter=None):
    return solve0(self, params, x_init, _pad(w_init, self.nw), max_iter)
  ippas.IpPasSolver.solve = solve
  ippas.IpPasSolver._fric_patched = True
  try:
    import ippas_resume
    st0 = ippas_resume.Resumable.start
    def start(self, params, x_init, w_init, chunk_end, max_iter=None):
      return st0(self, params, x_init, _pad(w_init, self.sv.nw), chunk_end, max_iter)
    ippas_resume.Resumable.start = start
  except ImportError:
    pass
  try:
    import hs_export
    st1 = hs_export.ExportedHomotopyIpPas.start
    def start_x(self, params, x_init, w_init, chunk_end, max_iter=None):
      return st1(self, params, x_init, _pad(w_init, self.sv.nw), chunk_end, max_iter)
    hs_export.ExportedHomotopyIpPas.start = start_x
  except ImportError:
    pass


def enable(rho=None, scope=None):
  global RHO, SCOPE, _PREV, FORCE, FLOOR
  FLOOR = float(os.environ.get('FRIC_FLOOR', FLOOR))
  FORCE = os.environ.get('FRIC_FORCE') == '1'
  RHO = float(os.environ.get('FRIC_RHO', '0') if rho is None else rho)
  SCOPE = scope or os.environ.get('FRIC_SCOPE', 'robot_object')
  os.environ['IPPAS_EXPORT'] = ''
  if _PREV is None:
    _PREV = trajopt.lifted_shooting_transcription
  trajopt.lifted_shooting_transcription = _wrapped
  _trx.lifted_shooting_transcription = _wrapped
  _patch_solvers()


def ncf_of(trans, nu):
  """Contact-force columns of a transcription (without FRIC's r)."""
  return int(trans.nw) - nu - int(getattr(trans.dynamics, 'n_fric', 0))
