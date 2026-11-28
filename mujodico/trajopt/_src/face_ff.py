"""Planning-only per-face far-field contact candidates (prototype: planar boxes).

MJX reports one contact per geom pair, at the nearest point, so a face of a box that is not the nearest
feature has no contact candidate, no lifted force and no gradient: the planner cannot "see" that pushing on
a farther face would help.  This module adds, for every (sphere, box) geom pair on different bodies, one
lifted normal-force candidate per side face of the box (box-local +-x, +-y), with

  far-field law   cf_f = weight * w_f * 2 sigma / (d_f + reg)
    d_f   free-space distance from the sphere surface to face f (straight to the face if the face is
          visible from the sphere centre, otherwise around the box corners),
    w_f   1 - exp(-(d_f - d_min) / ell): 0 for the nearest face of the pair (that one is MJX's own contact),
          -> 1 for farther faces, so near contact the planning model is unchanged,
    sigma the planning law's contact smoothing, so the term follows the smoothing homotopy and vanishes
          with it (2 sigma / d is the far-field tail of the smoothed Hunt-Crossley law, see calibrate());
  dynamics        the force acts as a frictionless normal contact on face f at the sphere's closest point
                  on that face: qfrc = J_f^T cf_f, J_f = d psi_f / dq, psi_f = (p_sphere - w_f) . n_f with
                  the witness point w_f held fixed in the box frame.

The true law (true_step) never applies these forces; truth evaluation is unchanged.
Prototype limits: planar (box rotation about world z, faces +-z ignored); nq == nv; the around-the-box
distance of a geom ignores the other geoms of the same body; faces fully covered by another box geom of
the same body are dropped (e.g. the top of the T's stem).
"""
from typing import NamedTuple, Callable
import numpy as np
import jax
import jax.numpy as jp
import mujoco
from mujodico import mjx


class FaceFF(NamedTuple):
  n: int
  law: Callable        # law(x, sigma) -> (n,) lifted forces
  qfrc: Callable       # qfrc(x, cf_ext) -> (nv,) generalized force
  cands: list          # (sphere geom, box geom, axis, sign)


def _covered(m, bg, a, s, tol=1e-6):
  """Face (a, s) of box geom bg lies entirely inside/on other box geoms of the same body."""
  h = m.geom_size[bg]
  ts = np.linspace(-1.0, 1.0, 9)
  pts = np.zeros((9, 3))
  pts[:, a] = s * h[a]
  pts[:, 1 - a] = ts * h[1 - a]
  R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[bg]); R = R.reshape(3, 3)
  pb = pts @ R.T + m.geom_pos[bg]                      # body frame
  ok = np.zeros(9, bool)
  for og in range(m.ngeom):
    if og == bg or m.geom_bodyid[og] != m.geom_bodyid[bg] or m.geom_type[og] != mujoco.mjtGeom.mjGEOM_BOX:
      continue
    Ro = np.zeros(9); mujoco.mju_quat2Mat(Ro, m.geom_quat[og]); Ro = Ro.reshape(3, 3)
    pl = (pb - m.geom_pos[og]) @ Ro
    ok |= np.all(np.abs(pl) <= m.geom_size[og] + tol, axis=1)
  return bool(ok.all())


_BIG = 1e3   # finite stand-in for 'no path' (keeps gradients finite)


def _seg_blocked(p, c, h):
  """Does the open segment p -> c pass through the interior of the rectangle |x| < h (2D)?"""
  hs = h * (1.0 - 1e-4)
  dvec = c - p
  small = jp.abs(dvec) < 1e-12
  safe = jp.where(small, 1.0, dvec)
  t1 = (-hs - p) / safe; t2 = (hs - p) / safe
  lo = jp.where(small, jp.where(jp.abs(p) < hs, -jp.inf, jp.inf), jp.minimum(t1, t2))
  hi = jp.where(small, jp.where(jp.abs(p) < hs, jp.inf, -jp.inf), jp.maximum(t1, t2))
  tlo = jp.maximum(jp.max(lo), 0.0); thi = jp.minimum(jp.min(hi), 1.0)
  return thi - tlo > 1e-9


def _face_dist(p, h, a, s):
  """Free-space distance from point p (box-local 2D) to face (a, s) of the rectangle |x| <= h."""
  corners = jp.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]]) * h     # counter-clockwise
  def nrm(v):
    return jp.sqrt(jp.sum(v * v) + 1e-18)
  vis = jax.vmap(lambda c: ~_seg_blocked(p, c, h))(corners)
  direct = jax.vmap(lambda c: nrm(p - c))(corners)
  # geodesic to each corner: direct if visible, else via a visible adjacent corner
  def geo(i):
    j1, j2 = (i + 1) % 4, (i + 3) % 4
    via1 = jp.where(vis[j1], direct[j1] + nrm(corners[j1] - corners[i]), _BIG)
    via2 = jp.where(vis[j2], direct[j2] + nrm(corners[j2] - corners[i]), _BIG)
    return jp.where(vis[i], direct[i], jp.minimum(via1, via2))
  g = jax.vmap(geo)(jp.arange(4))
  # face endpoints (corner indices) and the straight distance when the face is visible
  w = p.at[a].set(s * h[a]).at[1 - a].set(jp.clip(p[1 - a], -h[1 - a], h[1 - a]))
  visible = s * p[a] > h[a]
  ends = {(0, 1.0): (0, 3), (0, -1.0): (1, 2), (1, 1.0): (0, 1), (1, -1.0): (2, 3)}[(a, s)]
  around = jp.minimum(g[ends[0]], g[ends[1]])
  inside = jp.all(jp.abs(p) < h)                       # penetrating: signed depth to this face's plane
  return jp.where(inside, s * p[a] - h[a], jp.where(visible, nrm(p - w), around)), w


def build(model, data, mjmodel, weight=1.0, reg=0.005, ell=0.01):
  m = mjmodel
  assert m.nq == m.nv, 'face far-field prototype needs nq == nv'
  S, BX = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_BOX
  cands, pairs = [], {}
  for sg in range(m.ngeom):
    if m.geom_type[sg] != S:
      continue
    for bg in range(m.ngeom):
      if m.geom_type[bg] != BX or m.geom_bodyid[bg] == m.geom_bodyid[sg]:
        continue
      if not ((m.geom_contype[sg] & m.geom_conaffinity[bg]) or (m.geom_contype[bg] & m.geom_conaffinity[sg])):
        continue
      for a in (0, 1):
        for s in (1.0, -1.0):
          if not _covered(m, bg, a, s):
            pairs.setdefault((sg, bg), len(pairs))
            cands.append((sg, bg, a, s))
  n = len(cands)
  if n == 0:
    return None
  sgs = np.array([c[0] for c in cands]); bgs = np.array([c[1] for c in cands])
  axs = [c[2] for c in cands]; sgn = [c[3] for c in cands]
  pid = jp.asarray([pairs[(c[0], c[1])] for c in cands]); npair = len(pairs)
  H = jp.asarray(m.geom_size[bgs]); rad = jp.asarray(m.geom_size[sgs, 0])
  nq = m.nq

  def kin(q):
    d = mjx.kinematics(model, data.replace(qpos=q))
    ps, pb, Rb = d.geom_xpos[sgs], d.geom_xpos[bgs], d.geom_xmat[bgs]
    pl = jp.einsum('nji,nj->ni', Rb, ps - pb)            # sphere centre in box frame
    return ps, pb, Rb, pl

  def dists(pl):
    out, wit = [], []
    for i in range(n):
      d_, w_ = _face_dist(pl[i, :2], H[i, :2], axs[i], sgn[i])
      out.append(d_ - rad[i]); wit.append(w_)
    return jp.stack(out), jp.stack(wit)

  def law(x, sigma):
    _, _, _, pl = kin(x[:nq])
    d, _ = dists(pl)
    dmin = jax.ops.segment_min(d, pid, num_segments=npair)[pid]
    wf = 1.0 - jp.exp(-jp.maximum(d - dmin, 0.0) / ell)
    wf = wf * jp.clip(1.0 + dmin / 0.005, 0.0, 1.0)     # off once the pair penetrates > 5 mm (MJX's contact rules)
    return weight * wf * 2.0 * sigma / (jp.maximum(d, 0.0) + reg)

  def qfrc(x, cf):
    q = x[:nq]
    _, _, _, pl = kin(q)
    _, w2 = dists(pl)
    w3 = jax.lax.stop_gradient(jp.concatenate([w2, jp.clip(pl[:, 2:3], -H[:, 2:3], H[:, 2:3])], 1))
    nloc = np.zeros((n, 3)); nloc[np.arange(n), axs] = sgn
    nloc = jp.asarray(nloc)
    def psi(q_):
      ps, pb, Rb, _ = kin(q_)
      wp = pb + jp.einsum('nij,nj->ni', Rb, w3)
      nw = jp.einsum('nij,nj->ni', Rb, nloc)
      return jp.sum((ps - wp) * nw, axis=1)
    J = jax.jacfwd(psi)(q)
    return J.T @ cf

  return FaceFF(n=n, law=law, qfrc=qfrc, cands=cands)
