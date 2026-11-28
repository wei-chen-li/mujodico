"""Process-local patch: coupled far-field friction ("squeeze at a distance"), DESIGN_coupled_ff_friction.md.

At coarse contact smoothing only, robot contacts on the same free object that face each other get a pairwise squeeze
impulse.  Implemented inside the MJX SAP solver (so the lifted law Phi_eps used by both PLF-V stages and LFDDP's
linearization see it, and the true law -- smoothing 0 -- does not):

  phi_i, n_i  gap and push normal (object side) of contact i       (d._impl.contact dist / frame; static robot side)
  a_i  = l^2 / (l^2 + max(phi_i, 0)^2)        b_i = smoothstep(phi_i / m)   (0 in contact, 1 beyond m)
  o_ij = relu(-n_i . n_j)^2                     opposition
  lam_ij = kappa(eps) * F_o * dt * o_ij * sqrt(a_i b_i a_j b_j + 1e-12)      kappa(eps) = kappa0 * clip(eps / eps_ref, 0, 1)
  lam_i  = sum_j lam_ij,  spread equally over contact i's pyramid-edge rows (s_row = lam_i / n_rows)

Each pyramid-edge row r (J_r = J_n +- mu J_t) gets the extra impulse  s_row * (1 - tanh(v_r / v_s)):  at rest the
edges sum to a pure normal squeeze lam_i (tangential parts cancel); tangential sliding loads the edges unequally, a
friction-like drag up to ~mu lam_i.  Monotone non-increasing in v_r, so every SAP subproblem stays convex.  For exactly
opposed normals the squeezes on the object cancel; one contact alone gets nothing.

Environment: FFSQ_K0 (kappa0, default 0 = off), FFSQ_ELL (0.05 m), FFSQ_M (0.005 m), FFSQ_VS (0.05 m/s),
FFSQ_EPSREF (default: the planning transcription's contact_smoothing, i.e. sigma 1), FFSQ_P (2).  Requires IPPAS_EXPORT=''.
"""
import os, sys
import numpy as np
import jax
import jax.numpy as jp

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = {}


def _cfg():
  E = os.environ.get
  return dict(k0=float(E('FFSQ_K0', '0')), ell=float(E('FFSQ_ELL', '0.05')), m=float(E('FFSQ_M', '0.005')),
              vs=float(E('FFSQ_VS', '0.05')), epsref=E('FFSQ_EPSREF'), p=float(E('FFSQ_P', '2')))


def build_spec(task):
  """Static pair structure from the contact list (closure.spec): contact indices of robot geoms per object."""
  sys.path.insert(0, HERE)
  import closure as CL
  import mujoco
  mm, O, info = CL.spec(task)
  m = task.model
  ci, cj, fo = [], [], []
  robot_first = {}
  for o in O:
    rows = []
    for g, pidx, pfirst in zip(o['geoms'], o['pair_idx'], o['pair_gr_first']):
      for k, f in zip(pidx, pfirst):
        rows.append((k, g)); robot_first[k] = f
    mass = float(m.body_subtreemass[o['body']])
    F = mass * float(np.linalg.norm(m.opt.gravity))
    for a in range(len(rows)):
      for b in range(a + 1, len(rows)):
        if rows[a][1] != rows[b][1]:
          ci.append(rows[a][0]); cj.append(rows[b][0]); fo.append(F)
  ks = sorted(robot_first)
  sgn = np.zeros(max(ks) + 1 if ks else 0)
  for k in ks:
    sgn[k] = 1.0 if robot_first[k] else -1.0   # +: robot geom is geom1 -> frame normal points robot -> object
  cfg = _cfg()
  eps_ref = float(cfg['epsref']) if cfg['epsref'] else float(task.contact_smoothing)
  SPEC.update(ci=np.asarray(ci, int), cj=np.asarray(cj, int), F=np.asarray(fo), sgn=sgn, eps_ref=eps_ref,
              objects=[o['name'] for o in O], npairs=len(ci), ncon=None, **cfg)
  return SPEC


def squeeze_per_contact(d, eps, S=None):
  """lam_i (impulse) per contact of d._impl.contact (zeros for contacts outside the spec)."""
  S = SPEC if S is None else S
  ct = d._impl.contact
  ncon = ct.dist.shape[0]
  lam = jp.zeros(ncon)
  if S.get('npairs', 0) == 0 or S['k0'] == 0:
    return lam
  ci, cj = jp.asarray(S['ci']), jp.asarray(S['cj'])
  sgn = jp.zeros(ncon).at[:len(S['sgn'])].set(jp.asarray(S['sgn']))
  phi = ct.dist
  n = ct.frame[:, 0, :] * sgn[:, None]                     # push direction on the object
  ph = jp.maximum(phi, 0.0)
  a = S['ell'] ** 2 / (S['ell'] ** 2 + ph ** 2)
  t = jp.clip(phi / S['m'], 0.0, 1.0)
  b = t * t * (3.0 - 2.0 * t)
  w = a * b
  opp = jp.maximum(-jp.sum(n[ci] * n[cj], -1), 0.0) ** S['p']
  kap = S['k0'] * jp.clip(eps / S['eps_ref'], 0.0, 1.0)
  lij = kap * jp.asarray(S['F']) * S['dt'] * opp * jp.sqrt(w[ci] * w[cj] + 1e-12)
  lam = lam.at[ci].add(lij).at[cj].add(lij)
  return lam


def apply():
  from mujodico.mjx._src import solver_sap as SS
  from mujodico.mjx._src import constraint, collision_driver
  from mujodico.mjx._src.types import ConstraintType
  from mujodico.examples.methods import transcription_lifted_multiple_shooting as TR
  assert os.environ.get('IPPAS_EXPORT', None) == '', "set IPPAS_EXPORT='' with the ffsq patch"
  if getattr(SS, '_ffsq_patched', False):
    return

  class SqueezeHC(SS.SapHuntCrossleyNormalContactConstraint):
    squeeze: jax.Array = None
    vs: float = 0.05

    def calc_impulse(self, vc):
      return super().calc_impulse(vc) + self.squeeze * (1.0 - jp.tanh(vc / self.vs))

    def calc_impulse_grad(self, vc):
      th = jp.tanh(vc / self.vs)
      return super().calc_impulse_grad(vc) - self.squeeze * (1.0 - th * th) / self.vs

  orig = SS.Context._build_constraints

  def _build_constraints(m, d, cho_qM):
    cons, masks = orig(m, d, cho_qM)
    if not SPEC or SPEC['k0'] == 0:
      return cons, masks
    efc_type = constraint.make_efc_type(m)
    dim = collision_driver.make_condim(m)
    addr = constraint.make_efc_address(m, dim, efc_type)
    ncon = d._impl.contact.dist.shape[0]
    if ncon != len(addr):
      return cons, masks
    S = dict(SPEC); S['dt'] = float(m.opt.timestep)
    eps = jp.asarray(m.opt._impl.contact_smoothing)
    lam = squeeze_per_contact(d, eps, S)
    if os.environ.get('FFSQ_DEBUG'):
      jax.debug.print('ffsq eps {e} dist {p} lam {l}', e=eps, p=d._impl.contact.dist[jp.asarray(np.unique(np.r_[S['ci'], S['cj']]))],
                      l=lam[jp.asarray(np.unique(np.r_[S['ci'], S['cj']]))])
    out = []
    for c, mk in zip(cons, masks):
      if type(c) is SS.SapHuntCrossleyNormalContactConstraint:
        # rows of this mask -> contact index and row count (pyramidal: 2 (dim - 1) rows; frictionless: 1)
        row_k = np.full(len(mk), -1); nrow = np.ones(len(mk))
        pos = {int(r): i for i, r in enumerate(mk)}
        for k in range(ncon):
          nr = 1 if efc_type[addr[k]] == ConstraintType.CONTACT_FRICTIONLESS else 2 * (int(dim[k]) - 1)
          for r in range(addr[k], addr[k] + nr):
            if r in pos:
              row_k[pos[r]] = k; nrow[pos[r]] = nr
        valid = row_k >= 0
        sq = jp.where(jp.asarray(valid), lam[jp.asarray(np.maximum(row_k, 0))] / jp.asarray(nrow), 0.0)
        c = SqueezeHC(phi0=c.phi0, stiffness=c.stiffness, hunt_crossley_damping=c.hunt_crossley_damping, dt=c.dt,
                      contact_smoothing=c.contact_smoothing, far_field_margin=c.far_field_margin,
                      lookahead_ref=c.lookahead_ref, squeeze=sq, vs=SPEC['vs'])
      out.append(c)
    return out, masks

  SS.Context._build_constraints = staticmethod(_build_constraints)
  SS._ffsq_patched = True

  cls = TR.LiftedMultipleShootingTranscription
  if not getattr(cls, '_ffsq_spec_hook', False):
    o_init = cls.__init__

    def __init__(self, task, *a, **k):
      if not SPEC:
        try:
          build_spec(task)
          print('ffsq patch:', {k_: SPEC[k_] for k_ in ('k0', 'ell', 'm', 'vs', 'eps_ref', 'p', 'objects', 'npairs')}, flush=True)
        except ValueError as e:   # no free-body objects in the contact list: squeeze off
          SPEC.update(k0=0.0, npairs=0)
          print('ffsq patch: no free-body objects, squeeze OFF', repr(e)[:80], flush=True)
      o_init(self, task, *a, **k)
      # the solver sees eps = transcription.contact_smoothing * sigma (task value x 0.01): reference = sigma 1
      if SPEC.get('npairs', 0) and not os.environ.get('FFSQ_EPSREF') and not SPEC.get('_eps_from_trans'):
        SPEC['eps_ref'] = float(self.contact_smoothing); SPEC['_eps_from_trans'] = True
        print('ffsq patch: eps_ref from transcription =', SPEC['eps_ref'], flush=True)
    cls.__init__ = __init__
    cls._ffsq_spec_hook = True
