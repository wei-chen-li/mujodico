"""Shape rounding (HANDOFF_model_homotopy.md section 4): process-local patch of MJX's (SPHERE, BOX) collider.

Pad sphere (centre p, radius r_s) against a box with half-sizes h, blur g in [0, 1]:
    rho = g * min(h);  core = h - rho;  q = clip(p_local, -core, core);  dist = |p_local - q| - rho - r_s
g = 0.001 is the package collider (bit-identical); g = 1 makes a cube its inscribed sphere and a bar (a, a, L) a capsule.

Env:
  ROUND_G      blur of PLANNING models (contact_far_field_margin >= 0; LMS_KW sets 0.01)   default 0 = off
  ROUND_GJ     blur of JUDGE models (far-field margin -1: truem, sim_true)                  default 0 = sharp judge
  ROUND_SCOPE  robot (default): only pairs whose SPHERE geom is on a body under an actuated joint | all
  ROUND_MODE   in (default: rounded shape) | normal (FA-3: sharp gap and point, rounded normal only)
               | cyl (FA-1a: only the vertical edges rounded; g = 1 on a cube = upright cylinder)
               | dome (OUTER: true box smooth-union a sphere of radius g*min(hx,hy) on the top face; DOME_K blend)
               | fat (OUTER: box dilated by g*min(h), i.e. fattened pads)
               | ncyl (2026-11-25 mech: TRUE gap and contact point; side-contact normal turned to the horizontal
                 radial direction of an upright cylinder, weight g; top/bottom contacts unchanged)
               | ncore (2026-11-26: TRUE gap and point; normal = unit((1 - g) n_true + g n_core), n_core = the g = 1
                 'normal' direction; g > 1 extrapolates; out-of-scope pairs exactly true)
               | ncorep / ncylp (2026-11-27: ncore / ncyl with the contact POINT moved onto the blurred normal's line through the
                 sphere centre, so the blurred force carries no spurious torque about the core / the vertical axis)
               | ocyl (OUTER, 2026-11-25 mech: upright cylinder CIRCUMSCRIBED about the box footprint, radius
                 g*|(hx,hy)|, box height; g = 1 contains the box)

The planning/judge split keys on the static float m.opt._impl.contact_far_field_margin (a pytree META field, so it is a
Python float at trace time).  Inside one transcription, step1 (the contact law) and step2 (_step_given_efc_force) both use
models carrying the same margin, so the lifted dynamics and the force application see the same geometry.
Requires IPPAS_EXPORT='' (the on-disk export cache is keyed on the package source, not on this patch)."""
import os
import numpy as np

DOME_K = float(os.environ.get('DOME_K', '0.5') or 0.5)


def _env():
  return dict(g=float(os.environ.get('ROUND_G', '0') or 0), gj=float(os.environ.get('ROUND_GJ', '0') or 0),
              scope=os.environ.get('ROUND_SCOPE', 'robot'), mode=os.environ.get('ROUND_MODE', 'in'))


_ROBOT_CACHE = {}


def robot_geom_mask(m):
  """bool per geom: its body's chain to the world has an ACTUATED joint and no free joint (as reach_patch._robot_bodies).
  Works on an mjx Model (integer index fields are static numpy arrays) or a MjModel."""
  arrs = [np.asarray(getattr(m, k)) for k in ('geom_bodyid', 'body_parentid', 'body_jntadr', 'body_jntnum', 'jnt_type',
                                               'actuator_trnid', 'actuator_trntype')]
  key = tuple(a.tobytes() for a in arrs)
  if key in _ROBOT_CACHE:
    return _ROBOT_CACHE[key]
  gb, par, ja, jn, jt, trn, trt = arrs
  act = {int(trn[a, 0]) for a in range(trn.shape[0]) if int(trt[a]) == 0}   # mjTRN_JOINT = 0
  nb = par.shape[0]
  robot = np.zeros(nb, bool)
  for b in range(1, nb):
    c = b; has_free = False; has_act = False
    while c > 0:
      for j in range(ja[c], ja[c] + jn[c]):
        if int(jt[j]) == 0:   # mjJNT_FREE
          has_free = True
        elif j in act:
          has_act = True
      c = int(par[c])
    robot[b] = has_act and not has_free
  out = robot[gb]
  _ROBOT_CACHE[key] = out
  _ROBOT_CACHE[('body',) + key] = robot
  return out


def robot_body_mask(m):
  robot_geom_mask(m)
  arrs = [np.asarray(getattr(m, k)) for k in ('geom_bodyid', 'body_parentid', 'body_jntadr', 'body_jntnum', 'jnt_type',
                                               'actuator_trnid', 'actuator_trntype')]
  return _ROBOT_CACHE[('body',) + tuple(a.tobytes() for a in arrs)]


def blur_of(m, cfg=None):
  cfg = cfg or _env()
  ffm = getattr(m.opt._impl, 'contact_far_field_margin', None)
  if ffm is None:   # as solver_sap._far_field_margin: None = default -1 (judge / legacy law)
    ffm = -1.0
  if not isinstance(ffm, (float, int)):
    raise TypeError(f'round_patch: far-field margin marker is traced ({type(ffm)}); cannot tell planning from judge')
  if ffm >= 0 and os.environ.get('BLUR_SCHED') and round((ffm - round(ffm, 6)) * 1e9) in (2, 3):   # 3: the nx mass-ramp middle model
    return float(os.environ['BLUR_SCHED'].split(':')[0])   # 2026-11-26 blur schedule: the early-exploration model (+2e-9 marker)
  if ffm >= 0 and os.environ.get('ROUND_SPLIT') == '1' and abs(ffm - round(ffm, 6)) > 1e-12:
    return 0.0   # 2026-11-26 B-ii: the LFDDP planning model (margin + 1e-9 marker) keeps the TRUE normals
  return cfg['g'] if ffm >= 0 else cfg['gj']


def make_collider(orig, cfg=None):
  import jax
  from jax import numpy as jp
  from mujodico.mjx._src import math as mmath
  from mujodico.mjx._src import collision_primitive as CP
  cfg = cfg or _env()

  def one_cyl(sp, sr, bp, bm, bh, gpair):
    # FA-1 (a): only the VERTICAL edges rounded (box-local z = up for the bench objects): the shape is the product
    # (rounded rectangle in xy, fillet rho = g * min(h_x, h_y)) x [-h_z, h_z]; g = 1 on a cube = upright cylinder.
    rho = jp.min(bh[:2]) * gpair
    p = bm.T @ (sp - bp)
    cxy = bh[:2] - rho
    qxy = jp.clip(p[:2], -cxy, cxy); dv = p[:2] - qxy
    nn = jp.sqrt(jp.sum(dv * dv) + 1e-30); out_xy = jp.sum(dv * dv) > 0
    fd = cxy - jp.abs(p[:2]); ax = jp.argmin(fd)
    fn = jp.zeros(2).at[ax].set(jp.where(p[:2][ax] >= 0, 1.0, -1.0))
    nxy = jp.where(out_xy, dv / nn, fn)
    sxy = jp.where(out_xy, nn - rho, -(rho + jp.min(fd)))
    sgz = jp.where(p[2] >= 0, 1.0, -1.0); sz = jp.abs(p[2]) - bh[2]
    both = (sxy > 0) & (sz > 0)
    a_, b_ = jp.where(both, sxy, 1.0), jp.where(both, sz, 1.0)
    dc = jp.sqrt(a_ * a_ + b_ * b_)
    d = jp.where(both, dc, jp.maximum(sxy, sz))
    n_both = jp.concatenate([nxy * a_, jp.array([sgz * b_])]) / dc
    n_xy = jp.concatenate([nxy, jp.zeros(1)]); n_z = jp.array([0.0, 0.0, sgz])
    nl = jp.where(both, n_both, jp.where(sxy >= sz, n_xy, n_z))
    dist = d - sr
    n = bm @ -nl
    pos = sp + n * (sr + 0.5 * dist)
    return dist, pos, mmath.make_frame(n)

  def sdf_dome(pl, bh, gpair):
    # OUTER dome (2026-11-25): smooth union of the TRUE box and a sphere of radius rd = g * min(h_x, h_y) centred on the
    # top face (box-local z up); polynomial smooth-min with blend k = DOME_K * rd.  smin <= min, so the shape CONTAINS
    # the true box; the side faces are exact except within ~k of the top edge.  g = 1 on the cube: 2.5 cm dome.
    rd = jp.min(bh[:2]) * gpair
    q = jp.abs(pl) - bh
    qo = jp.maximum(q, 0.0)
    d_box = jp.sqrt(jp.sum(qo * qo) + 1e-20) + jp.minimum(jp.max(q), 0.0)
    c = jp.array([0.0, 0.0, 1.0]) * bh[2]
    dv = pl - c
    d_sph = jp.sqrt(jp.sum(dv * dv) + 1e-20) - rd
    k = jp.maximum(DOME_K * rd, 1e-6)
    hh = jp.clip(0.5 + 0.5 * (d_sph - d_box) / k, 0.0, 1.0)
    return d_sph * (1 - hh) + d_box * hh - k * hh * (1 - hh)

  def one_dome(sp, sr, bp, bm, bh, gpair):
    pl = bm.T @ (sp - bp)
    d, gl = jax.value_and_grad(sdf_dome)(pl, bh, gpair)
    nl = gl / jp.sqrt(jp.sum(gl * gl) + 1e-20)
    dist = d - sr
    n = bm @ -nl
    pos = sp + n * (sr + 0.5 * dist)
    return dist, pos, mmath.make_frame(n)

  def one_fat(sp, sr, bp, bm, bh, gpair):
    # OUTER edge rounding = the box dilated by rho = g * min(h) (equivalently the pad sphere fattened by rho)
    rho = jp.min(bh) * gpair
    dist, pos, n = CP._sphere_box(sp, sr + rho, bp, bm, bh, jp.min(bh) * 0.001)
    return dist, pos, mmath.make_frame(n)

  def one_ocyl(sp, sr, bp, bm, bh, gpair):
    # OUTER cylinder (2026-11-25, handoff_2026-11-25_mech): the upright cylinder of radius R = g * |(h_x, h_y)| about the
    # box's vertical axis, height = the box height (flat top / bottom).  g = 1: circumscribed, CONTAINS the true box
    # (the true corners touch it; the face centres lie R - h inside).  Product-shape distance as one_cyl.
    R = jp.sqrt(jp.sum(bh[:2] ** 2)) * gpair
    p = bm.T @ (sp - bp)
    rr = jp.sqrt(jp.sum(p[:2] ** 2) + 1e-30)
    nxy = p[:2] / rr
    sxy = rr - R
    sgz = jp.where(p[2] >= 0, 1.0, -1.0); sz = jp.abs(p[2]) - bh[2]
    both = (sxy > 0) & (sz > 0)
    a_, b_ = jp.where(both, sxy, 1.0), jp.where(both, sz, 1.0)
    dc = jp.sqrt(a_ * a_ + b_ * b_)
    d = jp.where(both, dc, jp.maximum(sxy, sz))
    n_both = jp.concatenate([nxy * a_, jp.array([sgz * b_])]) / dc
    n_xy = jp.concatenate([nxy, jp.zeros(1)]); n_z = jp.array([0.0, 0.0, sgz])
    nl = jp.where(both, n_both, jp.where(sxy >= sz, n_xy, n_z))
    dist = d - sr
    n = bm @ -nl
    pos = sp + n * (sr + 0.5 * dist)
    return dist, pos, mmath.make_frame(n)

  def one_ncyl(sp, sr, bp, bm, bh, gpair):
    # NORMAL-ONLY cylinder rounding (2026-11-25, handoff_2026-11-25_mech): gap and contact point of the TRUE box (no
    # corner strikes, no residual gap); only the contact NORMAL of side contacts is turned toward the horizontal radial
    # direction from the box's vertical axis (the normal an upright cylinder would have), weight g.  Top / bottom contacts
    # keep the true normal (weight = squared vertical component of the true normal).  With it, sliding a pad along a flat
    # face turns its force direction continuously, as on a round object.
    d0, p0, n0 = CP._sphere_box(sp, sr, bp, bm, bh, jp.min(bh) * 0.001)
    p = bm.T @ (sp - bp)
    tl = -(bm.T @ n0)                                   # true outward surface normal, box frame
    rr = jp.sqrt(jp.sum(p[:2] ** 2) + 1e-30)
    rad = jp.concatenate([p[:2] / rr, jp.zeros(1)])
    w = gpair * (1.0 - tl[2] ** 2)                      # no turning for top / bottom contacts
    nl = (1.0 - w) * tl + w * rad
    nl = nl / jp.sqrt(jp.sum(nl * nl) + 1e-30)
    n = bm @ -nl
    if cfg['mode'] == 'ncylp':   # 2026-11-27: contact point on the blurred normal's line through the sphere centre (see ncorep)
      p0 = jp.where(gpair > 0.0011, sp + n * (sr + 0.5 * d0), p0)
    return d0, p0, mmath.make_frame(n)

  def one_ncore(sp, sr, bp, bm, bh, gpair):
    # CORE-MODE NORMAL BLEND (2026-11-26, HANDOFF_curvature_and_patience.md 5.1): TRUE gap and contact point; normal
    # n = unit((1 - W) n_true + W n_round), n_round = unit(p - clip(p, -core, core)), core = h - min(h) (cube: its centre;
    # bar: its axis segment).  W = g; W = 1 reproduces ROUND_MODE=normal at g = 1; W > 1 extrapolates past n_round.
    # Pairs outside the scope (gpair = 0.001) keep the true normal exactly.
    d0, p0, n0 = CP._sphere_box(sp, sr, bp, bm, bh, jp.min(bh) * 0.001)
    p = bm.T @ (sp - bp)
    tl = -(bm.T @ n0)
    core = bh - jp.min(bh)
    dv = p - jp.clip(p, -core, core)
    s2 = jp.sum(dv * dv)
    nr = jp.where(s2 > 1e-20, dv / jp.sqrt(jp.where(s2 > 1e-20, s2, 1.0)), tl)
    w = jp.where(gpair > 0.0011, gpair, 0.0)
    nl = (1.0 - w) * tl + w * nr
    s3 = jp.sum(nl * nl)
    nl = jp.where(s3 > 1e-12, nl / jp.sqrt(jp.where(s3 > 1e-12, s3, 1.0)), tl)
    n = bm @ -nl
    if cfg['mode'] == 'ncorep':
      # 2026-11-27 (HANDOFF_collapse_and_restoration.md): TORQUE-CONSISTENT blur.  ncore applies the blurred (radial) force at the
      # TRUE contact point, which lies on the true normal's line: the force line misses the box centre by up to (gap + r) sin(angle
      # between the two normals) ~ 4 mm, a spurious torque that a round object would not get.  On the 100 g cube 1 mN m of torque
      # is 1.2 rad/s per step: these are the dynamics rows on which the lifted IP loses feasibility.  Here the point is moved onto
      # the blurred normal's line through the sphere centre (as the package collider does for its own normal), so with W = 1 the
      # pad force passes through the core (cube: its centre) exactly, as on a sphere.  Pairs outside the scope keep the true point.
      p0 = jp.where(gpair > 0.0011, sp + n * (sr + 0.5 * d0), p0)
    return d0, p0, mmath.make_frame(n)

  def one(sp, sr, bp, bm, bh, gpair):
    if cfg['mode'] in ('ncore', 'ncorep'):
      return one_ncore(sp, sr, bp, bm, bh, gpair)
    if cfg['mode'] in ('ncyl', 'ncylp'):
      return one_ncyl(sp, sr, bp, bm, bh, gpair)
    if cfg['mode'] == 'ocyl':
      return one_ocyl(sp, sr, bp, bm, bh, gpair)
    if cfg['mode'] == 'cyl':
      return one_cyl(sp, sr, bp, bm, bh, gpair)
    if cfg['mode'] == 'dome':
      return one_dome(sp, sr, bp, bm, bh, gpair)
    if cfg['mode'] == 'fat':
      return one_fat(sp, sr, bp, bm, bh, gpair)
    rho = jp.min(bh) * gpair
    dist, pos, n = CP._sphere_box(sp, sr, bp, bm, bh, rho)
    if cfg['mode'] == 'normal':   # sharp gap and contact point, rounded normal (FA-3)
      d0, p0, _ = CP._sphere_box(sp, sr, bp, bm, bh, jp.min(bh) * 0.001)
      dist, pos = d0, p0
    return dist, pos, mmath.make_frame(n)

  def collide(m, d, key, geom):
    g = blur_of(m, cfg)
    if g <= 0.0:
      return orig(m, d, key, geom)
    g1, g2 = geom.T
    if cfg['scope'] == 'robot':
      mask = jp.asarray(robot_geom_mask(m))[g1]
      gpair = jp.where(mask, g, 0.001)
    else:
      gpair = jp.full(g1.shape, g)
    dist, pos, frame = jax.vmap(one)(d.geom_xpos[g1], m.geom_size[g1, 0], d.geom_xpos[g2], d.geom_xmat[g2],
                                     m.geom_size[g2, :3], gpair)
    return dist, pos, frame

  collide.ncon = 1
  collide._round_cfg = dict(cfg)
  return collide


def apply():
  from mujodico.mjx._src import collision_driver as CD
  from mujodico.mjx._src.types import GeomType
  k = (GeomType.SPHERE, GeomType.BOX)
  if getattr(CD._COLLISION_FUNC[k], '_round_cfg', None) is not None:
    return
  assert os.environ.get('IPPAS_EXPORT', None) == '', 'round_patch needs IPPAS_EXPORT=""'
  cfg = _env()
  CD._COLLISION_FUNC[k] = make_collider(CD._COLLISION_FUNC[k], cfg)
  print('round patch:', {('ROUND_' + a.upper()): v for a, v in cfg.items()}, flush=True)
