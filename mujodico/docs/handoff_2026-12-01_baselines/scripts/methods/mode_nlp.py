"""Shared contact-mode vocabulary + mode-fixed NLP for the mode-search baselines (CoMET, MCTS+IPOPT).

Reference: Li & Chalvatzaki, "Contact-Rich Motion Planning via GPU-Parallel Mode Evaluation" (arXiv 2609.21803), Sec. III.
No official code exists; this is a reimplementation built on this repo's MuJoCo dynamics so the plans are in the task's
own control convention (pusher velocity commands) and need no transfer.

Mode vocabulary (planar pushing, PushBox2d / PushT2dHard)
---------------------------------------------------------
  mode 0       = free motion (no contact)
  mode 1..F    = pusher sphere on object face f (F = 4 box, 8 tee; faces = edges of the object's outer polygon,
                 extracted from the MuJoCo box geoms of the object body, CCW order)
Rules (reproduce the paper's admissible counts exactly: box 601 / tee 2289 orders at S <= 6, box 6297 at S <= 8):
  the order starts in free motion; consecutive segments differ; face -> face only between adjacent faces (sliding
  around a convex/concave corner), any other face change goes through free motion.

Mode-fixed NLP (direct transcription on the repo's contact-implicit dynamics)
-----------------------------------------------------------------------------
`trajopt.contact_implicit_transcription` gives x+ = f(x, w), w = (u, lambda) with one frictionless contact row per
(pusher, object geom) pair (MuJoCo condim 1), and the MPCC 0 <= lambda_c  _|_  phi_c(x+) >= 0.  Fixing the mode of stage
k (stage k = interval [k, k+1]) turns it into a smooth NLP:
  free        : lambda_c = 0 for every row,  phi_c(x_{k+1}) >= 0
  face f (geom row c*):  phi_c*(x_{k+1}) = 0, lambda_c* >= 0;  lambda_c = 0, phi_c(x_{k+1}) >= 0 for c != c*;
                 face region (body frame pusher centre p, face p0->p1, outward normal n):
                 m <= (p - p0).t <= L - m (m = FACE_MARGIN = 5 mm),  (p - p0).n >= 0
plus u bounds, lambda >= 0, and the task's state bounds (|slide joints| <= 1; the contact-implicit dynamics does not
apply joint limits).  Rows are laid out in FIXED positions and disabled rows are multiplied by a 0/1 mask (paper's
"mode masks"), so every order shares array shapes (vmap over orders).
Interval allocation: deterministic near-uniform split of the N stages over the S segments (paper, Sec. III-A), and
(timing='segment', default) one optimised time step per segment, h_s in [0.25, 2.5] dt, via the augmented state
x~ = (x, tau, h) and input w~ = (u, lambda, delta) (stage step h + delta, delta = 0 inside a segment, tau_N = N dt);
the plan is resampled to the task's fixed dt grid for execution (to_task_controls).  timing='fixed': h = dt.
The NLP's contact force is applied along the analytic sphere-box normal inside the repo's MJX step (see ModeNLP).
Objective: the task's own quadratic cost (bl_common.task_cost).  Violation v = max(||g||_inf, ||[h]_+||_inf).
"""
import functools
import itertools
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
if _SCRIPTS not in sys.path:
  sys.path.insert(0, _SCRIPTS)

FREE = 0
# face-region margin: contact points stay >= 5 mm from the face ends (MuJoCo's sphere-box contact normal has a kink
# at the box corner; a contact pinned exactly at the corner stalls Gauss-Newton / IPOPT line searches)
FACE_MARGIN = 0.005


# ----------------------------------------------------------------------------------------------------------------------
# geometry: outer polygon faces of a union of axis-aligned boxes (object body frame)
# ----------------------------------------------------------------------------------------------------------------------
def _box_faces(boxes, eps=1e-6):
  """boxes: list of (geom_index, centre(2), half(2)).  Returns faces [geom_index, p0, p1, n] of the union's boundary:
  CCW orientation (outward normal n = (p1 - p0) rotated by -90 deg), collinear pieces merged, sorted into a ring."""
  pieces = []
  for gi, c, h in boxes:
    cx, cy = c
    hx, hy = h
    # CCW corners; edge i from corner i to i+1; outward normal to the right of travel for CW... compute explicitly
    corners = [np.array([cx + hx, cy - hy]), np.array([cx + hx, cy + hy]), np.array([cx - hx, cy + hy]),
               np.array([cx - hx, cy - hy])]
    for i in range(4):
      a, b = corners[i], corners[(i + 1) % 4]
      t = (b - a) / np.linalg.norm(b - a)
      n = np.array([t[1], -t[0]])                         # CCW polygon: outward normal = travel rotated by -90 deg
      # breakpoints along the edge from all box coordinates
      ss = {0.0, 1.0}
      L = np.linalg.norm(b - a)
      for _, c2, h2 in boxes:
        for v in (c2 - h2, c2 + h2):
          for k in range(2):
            if abs(t[k]) > 0.5:
              s = (v[k] - a[k]) / (b[k] - a[k])
              if 0 < s < 1:
                ss.add(float(s))
      ss = sorted(ss)
      for s0, s1 in zip(ss[:-1], ss[1:]):
        mid = a + (b - a) * 0.5 * (s0 + s1)
        # boundary piece iff the point just outside it is in no box (closed test drops shared / internal edges)
        if not _on_other(mid + 1e-5 * n, boxes):
          pieces.append([gi, a + (b - a) * s0, a + (b - a) * s1, n])
  # merge collinear consecutive pieces of the same geom
  merged = []
  for p in pieces:
    for q in merged:
      if q[0] == p[0] and np.allclose(q[3], p[3]) and np.allclose(q[2], p[1]):
        q[2] = p[2]
        break
    else:
      merged.append(list(p))
  # ring order: follow p1 -> next p0
  ring = [merged.pop(0)]
  while merged:
    end = ring[-1][2]
    j = int(np.argmin([np.linalg.norm(m[1] - end) for m in merged]))
    ring.append(merged.pop(j))
  return ring


def _on_other(q, boxes):
  """q strictly inside (or on the boundary of) a box -> True (closed test), used to drop shared/internal edges."""
  return any(np.all(np.abs(q - c) <= h + 1e-9) for _, c, h in boxes)


def _polyline_at(P, s):
  seg = [np.linalg.norm(P[i + 1] - P[i]) for i in range(len(P) - 1)]
  L = sum(seg)
  if L < 1e-12:
    return P[0]
  t = s * L
  for i, l in enumerate(seg):
    if t <= l or i == len(seg) - 1:
      return P[i] + (P[i + 1] - P[i]) * (min(t, l) / max(l, 1e-12))
    t -= l


class PlanarFaceModes:
  """Face-contact mode vocabulary for the planar pusher tasks (sphere pusher, box-union slider, frictionless)."""

  def __init__(self, task):
    import mujoco
    m = task.model
    self.model = m
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    self.qp = np.array([m.jnt_qposadr[jid(n)] for n in ('pusher_slide_x', 'pusher_slide_y')])
    self.qo = np.array([m.jnt_qposadr[jid(n)] for n in ('object_slide_x', 'object_slide_y', 'object_rotate')])
    pg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'pusher_geom')
    self.r_p = float(m.geom_size[pg, 0])
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'object')
    boxes = []
    for g in range(m.ngeom):
      if m.geom_bodyid[g] == ob:
        assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and np.allclose(m.geom_quat[g], [1, 0, 0, 0])
        boxes.append((g, m.geom_pos[g, :2].copy(), m.geom_size[g, :2].copy()))
    self.object_geoms = [b[0] for b in boxes]
    self.boxes = boxes
    faces = _box_faces(boxes)
    self.faces = [dict(geom=f[0], p0=f[1], p1=f[2], n=f[3], L=float(np.linalg.norm(f[2] - f[1])),
                       t=(f[2] - f[1]) / np.linalg.norm(f[2] - f[1])) for f in faces]
    self.F = len(self.faces)
    self.n_modes = self.F + 1
    # adjacency: faces sharing an endpoint (ring neighbours)
    self.adj = np.zeros((self.F, self.F), bool)
    for i in range(self.F):
      for j in range(self.F):
        if i != j and (np.allclose(self.faces[i]['p1'], self.faces[j]['p0']) or
                       np.allclose(self.faces[j]['p1'], self.faces[i]['p0'])):
          self.adj[i, j] = True

  # ---- routing (warm start only) ------------------------------------------------------------------------------
  def sd(self, q):
    q = np.atleast_2d(q)
    out = np.full(len(q), np.inf)
    for _, c, h in self.boxes:
      d = np.abs(q - c) - h
      out = np.minimum(out, np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0))
    return out

  def route(self, a, b, margin=0.01):
    import heapq
    clr = self.r_p - 5e-3

    def seg_ok(p, q):
      n = max(2, int(np.linalg.norm(q - p) / 0.002) + 2)
      return bool((self.sd(p + np.linspace(0, 1, n)[:, None] * (q - p)) >= clr).all())
    if seg_ok(a, b):
      return [a, b]
    d = self.r_p + margin
    V = [a, b]
    for f in self.faces:                                   # offset polygon corners (convex and concave)
      for p in (f['p0'], f['p1']):
        for sx in (-1, 1):
          for sy in (-1, 1):
            q = p + d * np.array([sx, sy])
            if self.sd(q)[0] >= self.r_p + 0.5 * margin:
              V.append(q)
    n = len(V)
    dist = [np.inf] * n
    prev = [-1] * n
    dist[0] = 0.0
    pq = [(0.0, 0)]
    while pq:
      dd, i = heapq.heappop(pq)
      if dd > dist[i]:
        continue
      if i == 1:
        break
      for j in range(n):
        if j != i:
          w = np.linalg.norm(V[j] - V[i])
          if dd + w < dist[j] and seg_ok(V[i], V[j]):
            dist[j], prev[j] = dd + w, i
            heapq.heappush(pq, (dist[j], j))
    if not np.isfinite(dist[1]):
      return [a, b]
    path = [1]
    while path[-1] != 0:
      path.append(prev[path[-1]])
    return [V[i] for i in path[::-1]]

  # ---- rules -------------------------------------------------------------------------------------------------------
  def transition_ok(self, a, b):
    if a == b:
      return False
    if a == FREE or b == FREE:
      return True
    return bool(self.adj[a - 1, b - 1])

  def admissible(self, order):
    return (len(order) >= 1 and order[0] == FREE
            and all(self.transition_ok(a, b) for a, b in zip(order[:-1], order[1:])))

  def enumerate(self, s_max):
    out = []
    frontier = [(FREE,)]
    while frontier:
      out.extend(frontier)
      nxt = []
      for o in frontier:
        if len(o) < s_max:
          nxt.extend(o + (b,) for b in range(self.n_modes) if self.transition_ok(o[-1], b))
      frontier = nxt
    return out

  def edits(self, order, s_cap):
    """All admissible orders one insert / delete / substitute away."""
    out = []
    L = len(order)
    for i in range(L + 1):                         # insert at i
      if L < s_cap:
        for b in range(self.n_modes):
          o = order[:i] + (b,) + order[i:]
          if self.admissible(o):
            out.append(o)
    for i in range(L):                             # delete i
      o = order[:i] + order[i + 1:]
      if self.admissible(o):
        out.append(o)
    for i in range(L):                             # substitute i
      for b in range(self.n_modes):
        if b != order[i]:
          o = order[:i] + (b,) + order[i + 1:]
          if self.admissible(o):
            out.append(o)
    return out

  def neighborhood(self, order, r, s_cap):
    """N_r(m): orders reachable in <= r admissible edits (every intermediate order admissible), enumeration order."""
    seen = {order}
    out = []
    frontier = [order]
    for _ in range(r):
      nxt = []
      for o in frontier:
        for e in self.edits(o, s_cap):
          if e not in seen:
            seen.add(e)
            out.append(e)
            nxt.append(e)
      frontier = nxt
    return out

  # ---- stage parameters (mode masks) ----------------------------------------------------------------------------
  def stage_modes(self, order, N):
    """Near-uniform interval allocation: segment s gets stages [round(s N/S), round((s+1) N/S))."""
    S = len(order)
    b = np.round(np.arange(S + 1) * N / S).astype(int)
    md = np.zeros(N, int)
    for s in range(S):
      md[b[s]:b[s + 1]] = order[s]
    return md

  def stage_params(self, order, N, nc_rows, geom_row, timing=True):
    """Per-stage mode parameters, shape (N, nc + 18): [onehot(nc) | active, p0(2) t(2) L n(2) of stage k's face |
    the same 8 for stage k+1's face | seg_start (stage may change the time step) | last (terminal-time row)].  Stage k's rows act on x_{k+1}; the face region of stage k+1 is also imposed on
    x_{k+1} when stage k is free, i.e. on the state whose contact Jacobian applies the first force of a contact segment
    (time-stepping: force at x_k), so contact forces act on the face, not at the box corner (contact-normal kink)."""
    md = self.stage_modes(order, N)
    P = np.zeros((N, nc_rows + 18))
    if timing:                                        # seg_start: the stage may change the segment time step
      P[0, nc_rows + 16] = 1.0
      for b in np.round(np.arange(1, len(order)) * N / len(order)).astype(int):
        P[b, nc_rows + 16] = 1.0
    P[N - 1, nc_rows + 17] = 1.0                      # last stage: terminal-time row
    for k, mk in enumerate(md):
      if mk == FREE:
        continue
      f = self.faces[mk - 1]
      P[k, geom_row[f['geom']]] = 1.0
      blk = np.concatenate([[1.0], f['p0'], f['t'], [f['L']], f['n']])
      P[k, nc_rows:nc_rows + 8] = blk
      if k >= 1 and md[k - 1] == FREE:
        # free -> face: the state where the first contact force applies must lie in the face region.  Not at a
        # face -> face (corner) switch: the pusher cannot be in both regions at once; it passes the corner there.
        P[k - 1, nc_rows + 8:nc_rows + 16] = blk
    return P

  # ---- warm start: "the pusher is placed on each scheduled face during each contact segment" -----------------
  def warm_start(self, task, order, nw, nu, lam0=1.0, nx_aug=0):
    N = task.horizon
    dt = float(task.model.opt.timestep)
    md = self.stage_modes(order, N)
    x0, xg = np.asarray(task.x_0, float), np.asarray(task.x_goal, float)
    nq = task.model.nq
    contact = (md != FREE).astype(float)
    Nc = contact.sum()
    prog = np.concatenate([[0.0], np.cumsum(contact)]) / max(Nc, 1.0)     # object progress at x_0 .. x_N
    if Nc == 0:
      prog[:] = 0.0
    obj = x0[self.qo][None] + prog[:, None] * (xg[self.qo] - x0[self.qo])[None]
    # pusher targets: on the face of stage k-1's mode at x_k
    pus = np.full((N + 1, 2), np.nan)
    pus[0] = x0[self.qp]
    for k in range(N):
      if md[k] != FREE:
        f = self.faces[md[k] - 1]
        pb = 0.5 * (f['p0'] + f['p1']) + self.r_p * f['n']
        c, s = np.cos(obj[k + 1, 2]), np.sin(obj[k + 1, 2])
        pus[k + 1] = obj[k + 1, :2] + np.array([c * pb[0] - s * pb[1], s * pb[0] + c * pb[1]])
    # free stretches: from the last anchor to the next one along the shortest path around the object (inflated by
    # r + margin, object frame at the stretch's pose; visibility graph over offset corners), constant speed; a final
    # free stretch holds the last anchor.  A straight line through the object would put the sphere centre inside the
    # box, where MuJoCo's signed distance is flat (zero gradient) and the evaluator cannot recover.
    known = list(np.where(~np.isnan(pus[:, 0]))[0])
    for a, b in zip(known[:-1], known[1:]):
      if b - a <= 1:
        continue
      th = obj[a, 2]
      c, s = np.cos(th), np.sin(th)
      Rm = np.array([[c, -s], [s, c]])
      pa = Rm.T @ (pus[a] - obj[a, :2])
      cb, sb = np.cos(obj[b, 2]), np.sin(obj[b, 2])
      pb = np.array([[cb, sb], [-sb, cb]]) @ (pus[b] - obj[b, :2])     # anchor in its own (stage-b) body frame
      path = self.route(pa, pb)
      for k in range(a + 1, b):
        pus[k] = obj[a, :2] + Rm @ _polyline_at(path, (k - a) / (b - a))
    last = known[-1]
    pus[last + 1:] = pus[last]
    X = np.zeros((N + 1, task.nx))
    X[:, :] = x0[None]
    X[:, self.qp] = pus
    X[:, self.qo] = obj
    nv = task.model.nv
    vel = np.zeros((N + 1, nq))
    vel[1:] = (X[1:, :nq] - X[:-1, :nq]) / dt
    X[:, nq:nq + nv] = vel[:, :nv]
    W = np.zeros((N, nw))
    ub = np.asarray(task.u_bounds[1])
    W[:, :nu] = np.clip(vel[1:, self.qp], -ub, ub)       # velocity actuators: u ~ commanded pusher velocity
    for k in range(N):
      if md[k] != FREE:
        f = self.faces[md[k] - 1]
        W[k, nu + self._geom_row[f['geom']]] = lam0
    X[0] = x0
    if nx_aug:                                         # clock tau_k = k dt, step h = dt; delta = 0
      X = np.concatenate([X, np.arange(N + 1)[:, None] * dt, np.full((N + 1, 1), dt)], 1)
      W = np.concatenate([W, np.zeros((N, 1))], 1)
    return X, W


# ----------------------------------------------------------------------------------------------------------------------
# mode-fixed NLP functions (JAX)
# ----------------------------------------------------------------------------------------------------------------------
class ModeNLP:
  """JAX building blocks of the mode-fixed NLP for one task (shared by the IPOPT and the batched AL evaluators).

  Row layout (fixed; masks zero disabled rows):
    state rows at x_{k+1} with stage-k parameters P_k:
      s_eq (nc)              : onehot_c * phi_c(x)
      s_in (nc + 6 + 2 nb)   : (1 - onehot_c) * (-phi_c(x));  face region of stage k and of stage k+1 (3 rows each,
                               masked by their 'active' flags);  x bounds (lb - x, x - ub)
    control rows on w_k with P_k:
      c_eq (nc)              : (1 - onehot_c) * lambda_c
      c_in (nc + 2 nu)       : -lambda;  u_lb - u, u - u_ub
  Inequalities are h <= 0.
  """

  def __init__(self, task, space: PlanarFaceModes, contact_jac: str = 'analytic', timing: str = 'segment',
               h_range=(0.25, 2.5)):
    import jax
    import jax.numpy as jp
    from mujodico import mjx, trajopt
    from mujodico.examples.methods import util
    self.task, self.space = task, space
    m = task.model
    dyn, _, _, wb = trajopt.contact_implicit_transcription(mjmodel=m, u_bounds=task.u_bounds)
    self.dynamics_mjx = dyn
    mm = mjx.put_model(m, impl='jax', contact_approximation='conic')
    data = mjx.make_data(mm, impl='jax')
    d0 = jax.jit(mjx.fwd_position)(mm, data)
    efc_type = np.asarray(d0._impl.efc_type)
    con_geom = np.asarray(d0._impl.contact.geom)
    con_efc = np.asarray(d0._impl.contact.efc_address)
    keep = [i for i in range(len(con_efc)) if efc_type[con_efc[i]] in (mjx.ConstraintType.CONTACT_FRICTIONLESS,)]
    assert len(keep) == len(con_efc), 'planar vocabulary expects frictionless (condim 1) contacts only'
    self.nc = len(keep)
    pg = space.model.geom('pusher_geom').id
    geom_row = {}
    for r, i in enumerate(keep):
      g = [int(a) for a in con_geom[i]]
      assert pg in g
      geom_row[g[0] if g[1] == pg else g[1]] = r
    assert set(geom_row) == set(space.object_geoms), (geom_row, space.object_geoms)
    self.geom_row = geom_row
    space._geom_row = geom_row
    efc_idx = con_efc[keep]
    nq, nv = m.nq, m.nv
    # augmented state x~ = (x, tau, h), input w~ = (u, lambda, delta): segment time scaling (see module doc)
    self.timing = timing
    assert timing in ('segment', 'fixed')
    assert timing == 'fixed' or contact_jac == 'analytic'
    self.dt = dt = float(m.opt.timestep)
    self.nx0 = nx0 = task.nx
    self.nx, self.nu, self.nw, self.N = nx0 + 2, task.nu, int(wb[0].size) + 1, task.horizon
    self.T = self.N * dt
    assert self.nw == self.nu + self.nc + 1
    self.u_lb, self.u_ub = (np.asarray(a, float) for a in task.u_bounds)
    self.w_lb = np.concatenate([self.u_lb, np.zeros(self.nc), [-np.inf]])
    self.w_ub = np.concatenate([self.u_ub, np.full(self.nc, np.inf), [np.inf]])
    xlb, xub = (np.asarray(a, float) for a in task.x_bounds)
    hr = (h_range[0] * dt, h_range[1] * dt) if timing == 'segment' else (dt, dt)
    self.h_range = hr
    xlb = np.concatenate([xlb, [-np.inf, hr[0]]])
    xub = np.concatenate([xub, [np.inf, hr[1]]])
    self.xb_idx = np.where(np.isfinite(xlb) & np.isfinite(xub))[0]
    self.x_lb, self.x_ub = xlb[self.xb_idx], xub[self.xb_idx]
    self.n_seq, self.n_sin = self.nc + 1, self.nc + 6 + 2 * len(self.xb_idx)
    self.n_ceq, self.n_cin = self.nc + 1, self.nc + 2 * self.nu
    self.nP = self.nc + 18
    qp, qo = space.qp, space.qo
    nc, nu = self.nc, self.nu
    xb_idx, x_lb, x_ub, u_lb, u_ub = (jp.asarray(a) for a in (self.xb_idx, self.x_lb, self.x_ub, self.u_lb, self.u_ub))

    def phi_mjx(x):
      d = data.replace(qpos=x[:nq], qvel=x[nq:nq + nv], act=x[nq + nv:])
      d = mjx.fwd_position(mm, d)
      return d._impl.efc_pos[efc_idx]

    # Gap rows use the analytic sphere-box signed distance sd_box(p_body) - r, row-ordered like the MJX contacts.  It
    # equals MuJoCo's contact distance (efc_pos) whenever the sphere centre is outside the box (checked in
    # selftest()), but stays informative when the centre is inside the box, where MJX's value saturates (flat,
    # zero gradient) and the evaluators get stuck.
    row_boxes = sorted(((geom_row[g], c, h) for g, c, h in space.boxes), key=lambda t: t[0])
    bc = jp.asarray(np.stack([c for _, c, _ in row_boxes]))
    bh = jp.asarray(np.stack([h for _, _, h in row_boxes]))
    r_p = space.r_p

    def pusher_body(x):
      th = x[qo[2]]
      c, s = jp.cos(th), jp.sin(th)
      dw = x[qp] - x[qo[:2]]
      return jp.array([c * dw[0] + s * dw[1], -s * dw[0] + c * dw[1]])

    def phi(x):
      dd = jp.abs(pusher_body(x)[None] - bc) - bh                       # (nc, 2)
      out = jp.sqrt(jp.sum(jp.maximum(dd, 0.0) ** 2, -1) + 1e-12) - 1e-6 + jp.minimum(jp.max(dd, -1), 0.0)
      return out - r_p

    # Dynamics.  'mjx': the transcription's x+ = f(x, w) (contact forces mapped by MJX's efc_J).  'analytic' (default):
    # the same MJX step (_step_given_efc_force: mass matrix, damping, velocity actuators, implicitfast) with the
    # frictionless sphere-box contact force applied as a generalised force along the analytic signed-distance normal.
    # Identical to 'mjx' wherever MJX's sphere-box contact frame is smooth (checked in selftest(): ~1e-12), but MJX's
    # contact Jacobian is discontinuous (jacfwd vs finite differences off by O(100)) at the face/corner boundary of
    # the box, where both evaluators stalled.
    from mujodico.trajopt._src.experiment_transcriptions import _step_given_efc_force
    nefc = int(d0._impl.nefc)
    dof_p = np.array([m.jnt_dofadr[m.joint(n).id] for n in ('pusher_slide_x', 'pusher_slide_y')])
    dof_o = np.array([m.jnt_dofadr[m.joint(n).id] for n in ('object_slide_x', 'object_slide_y', 'object_rotate')])

    def sd_rows(pb):
      dd = jp.abs(pb[None] - bc) - bh
      return jp.sqrt(jp.sum(jp.maximum(dd, 0.0) ** 2, -1) + 1e-12) - 1e-6 + jp.minimum(jp.max(dd, -1), 0.0)

    def qfrc_contact(x, lam):
      th = x[qo[2]]
      c, s = jp.cos(th), jp.sin(th)
      Rm = jp.array([[c, -s], [s, c]])
      pb = pusher_body(x)
      nb = jax.jacfwd(sd_rows)(pb)                                         # (nc, 2) body-frame normals
      nb = nb / jp.linalg.norm(nb, axis=-1, keepdims=True)
      nw = nb @ Rm.T                                                       # world normals (object -> pusher)
      F = jp.sum(lam[:, None] * nw, 0)                                     # force on the pusher
      arm = x[qp] - x[qo[:2]]                                              # any point on the line of action
      tau = -jp.sum(lam * (arm[0] * nw[:, 1] - arm[1] * nw[:, 0]))         # torque on the object (force -lam n)
      q = jp.zeros(nv)
      q = q.at[dof_p].add(F)
      q = q.at[dof_o[:2]].add(-F)
      q = q.at[dof_o[2]].add(tau)
      return q

    def dyn_analytic(x, w, h):
      mh = mm.replace(opt=mm.opt.replace(timestep=h))
      return _step_given_efc_force(mh, x, w[:nlp_nu], jp.zeros(nefc), qfrc_contact(x, w[nlp_nu:nlp_nu + nc]))

    nlp_nu = m.nu
    dyn_mjx = dyn

    def dyn_aug(xa, wa):
      x, tau, h = xa[:nx0], xa[nx0], xa[nx0 + 1]
      hh = h + wa[-1]
      if contact_jac == 'analytic':
        xn = dyn_analytic(x, wa[:-1], hh)
      else:
        xn = dyn_mjx(x, wa[:-1])
      return jp.concatenate([xn, jp.stack([tau + hh, hh])])

    self.dynamics = dyn_aug
    dyn = self.dynamics
    T_end = self.T

    def s_rows(x, P):
      oh, act = P[:nc], P[nc]
      p0, t, L, n = P[nc + 1:nc + 3], P[nc + 3:nc + 5], P[nc + 5], P[nc + 6:nc + 8]
      ph = phi(x)
      pb = pusher_body(x)                                                   # pusher centre in the body frame
      tt = (pb - p0) @ t
      dn = (pb - p0) @ n
      a2, p02, t2, L2, n2 = P[nc + 8], P[nc + 9:nc + 11], P[nc + 11:nc + 13], P[nc + 13], P[nc + 14:nc + 16]
      tt2 = (pb - p02) @ t2
      dn2 = (pb - p02) @ n2
      eq = jp.concatenate([oh * ph, (P[nc + 17] * (x[nx0] - T_end))[None]])      # + terminal time tau_N = N dt
      xb = x[xb_idx]
      ineq = jp.concatenate([(1 - oh) * (-ph), act * jp.stack([FACE_MARGIN - tt, tt - L + FACE_MARGIN, -dn]),
                             a2 * jp.stack([FACE_MARGIN - tt2, tt2 - L2 + FACE_MARGIN, -dn2]), x_lb - xb, xb - x_ub])
      return eq, ineq

    def c_rows(w, P):
      oh = P[:nc]
      u, lam = w[:nu], w[nu:nu + nc]
      return (jp.concatenate([(1 - oh) * lam, ((1 - P[nc + 16]) * w[-1])[None]]),     # delta = 0 inside a segment
              jp.concatenate([-lam, u_lb - u, u - u_ub]))

    Q, Qf, R = (jp.asarray(a) for a in (task.Q, task.Qf, task.R))
    xg, ur, qi = jp.asarray(task.x_goal), jp.asarray(task.u_ref), task.quaternion_w_idxs

    def stage_cost(x, w):
      # the task's per-step cost, weighted by the stage's time step / dt (Riemann sum of the same running cost)
      return ((x[nx0 + 1] + w[-1]) / dt) * (util.state_cost(Q, xg, x[:nx0], qi) + util.control_cost(R, ur, w[:nu]))

    def terminal_cost(x):
      return util.state_cost(Qf, xg, x[:nx0], qi)

    self.phi_mjx = jax.jit(phi_mjx)
    self.phi, self.s_rows, self.c_rows = phi, s_rows, c_rows
    self.stage_cost, self.terminal_cost = stage_cost, terminal_cost
    self.x0 = np.concatenate([np.asarray(task.x_0, float), [0.0, dt]])

    def total_cost(X, W):
      return jp.sum(jax.vmap(stage_cost)(X[:-1], W)) + terminal_cost(X[-1])

    def violation(X, W, Ps):
      dfx = X[1:] - jax.vmap(dyn)(X[:-1], W)
      se, si = jax.vmap(s_rows)(X[1:], Ps)
      ce, ci = jax.vmap(c_rows)(W, Ps)
      return jp.max(jp.array([jp.max(jp.abs(dfx)), jp.max(jp.abs(se)), jp.max(jp.abs(ce)),
                              jp.max(jp.maximum(si, 0.0)), jp.max(jp.maximum(ci, 0.0))]))

    def rollout(x0, W):
      def step(x, w):
        xn = dyn(x, w)
        return xn, xn
      _, Xs = jax.lax.scan(step, x0, W)
      return jp.concatenate([x0[None], Xs], 0)

    self.total_cost = jax.jit(total_cost)
    self.violation = jax.jit(violation)
    self.rollout = jax.jit(rollout)

  def set_task(self, task):
    """Same task class, new seed (x_0).  The jitted functions do not depend on x_0 except `rollout`."""
    assert np.allclose(task.x_goal, self.task.x_goal) and np.allclose(task.Q, self.task.Q)
    self.task = task
    self.x0 = np.concatenate([np.asarray(task.x_0, float), [0.0, self.dt]])

  def params(self, order):
    return self.space.stage_params(order, self.N, self.nc, self.geom_row, self.timing == 'segment')

  def warm_start(self, order):
    return self.space.warm_start(self.task, order, self.nw - 1, self.nu, nx_aug=2)

  def task_states(self, X):
    return np.asarray(X)[..., :self.nx0]

  def to_task_controls(self, X, W):
    """Plan on the variable time grid tau_k (u_k held on [tau_k, tau_{k+1})) -> N controls on the task's fixed dt
    grid: time-average of the piecewise-constant command over each fixed step (velocity servo, time constant
    m / kv ~ 0.01 s << dt, so the commanded velocity profile is what matters)."""
    X, W = np.asarray(X), np.asarray(W)
    tau = X[:, self.nx0].copy()
    tau = np.maximum.accumulate(np.clip(tau, 0.0, None))
    tau[-1] = max(tau[-1], self.T)
    U = W[:, :self.nu]
    out = np.zeros((self.N, self.nu))
    for j in range(self.N):
      a, b = j * self.dt, (j + 1) * self.dt
      ov = np.clip(np.minimum(tau[1:], b) - np.maximum(tau[:-1], a), 0.0, None)
      out[j] = (ov[:, None] * U).sum(0) / max(ov.sum(), 1e-12) if ov.sum() > 0 else U[-1]
    return np.clip(out, self.u_lb, self.u_ub)

  def score(self, X, W, order):
    """(J, v) of a trajectory for a given order (paper's J_hat, v_hat)."""
    P = self.params(order)
    return float(self.total_cost(X, W)), float(self.violation(X, W, P))


def merit(J, v, mu=100.0, eps_feas=1e-3):
  return J + mu * max(v - eps_feas, 0.0)


def make_space(task):
  return PlanarFaceModes(task)


def count_admissible(task, s_max):
  return len(make_space(task).enumerate(s_max))


# ----------------------------------------------------------------------------------------------------------------------
# optional closed-loop execution of a plan (NOT part of CoMET / MCTS+IPOPT; off by default)
# ----------------------------------------------------------------------------------------------------------------------
_STEP = {}


def track_plan(nlp: ModeNLP, X, W, kv=10.0):
  """Body-frame deadbeat tracker of the planned pusher contact point, run under the honest true law and recorded as
  open-loop controls (same scheme as handoff_2026-12-01_pop/scripts/xfer_pusht.py, frame='body'):
    u_j = (w(pose_pred, p_b(t_{j+1})) - pusher_j) / dt + R(theta_j) F_b(t_j) / kv,   clipped to the u bounds,
  where p_b(t) is the planned pusher centre in the object frame and F_b(t) = -lambda n_b the planned force on the
  object (body frame), both interpolated from the plan's (variable) time grid to the task's fixed grid, and
  pose_pred = pose_j + dt * pose_vel_j.  Returns (us, X_true)."""
  import jax
  import jax.numpy as jp
  import bl_common as C
  task, sp = nlp.task, nlp.space
  sim = C._simulator(task)
  key = id(sim)
  if key not in _STEP:
    ts = sim.transcription.true_step
    with jax.default_device(jax.devices('cpu')[0]):
      _STEP[key] = jax.jit(lambda x, u: ts(x, u, jp.asarray(0.0))[0])
  step = _STEP[key]
  X, W = np.asarray(X), np.asarray(W)
  nx0, nu, nc, N, dt = nlp.nx0, nlp.nu, nlp.nc, nlp.N, nlp.dt
  tau = np.maximum.accumulate(X[:, nx0])
  qp, qo = sp.qp, sp.qo

  def body(x):
    c, s = np.cos(x[qo[2]]), np.sin(x[qo[2]])
    d = x[qp] - x[qo[:2]]
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])

  Pb = np.stack([body(x) for x in X])                                    # planned body-frame pusher centre at knots
  Fb = np.zeros((N, 2))
  for k in range(N):
    lam = W[k, nu:nu + nc]
    if lam.max() > 0:
      pb = Pb[k]
      for (g, c, h), l in zip(sorted(sp.boxes, key=lambda b: nlp.geom_row[b[0]]), lam):
        q = np.clip(pb, c - h, c + h)
        n = pb - q
        n = n / max(np.linalg.norm(n), 1e-9)
        Fb[k] += -l * n
  interp = lambda t: np.array([np.interp(t, tau, Pb[:, i]) for i in range(2)])
  x = np.asarray(task.x_0, float)
  us = np.zeros((N, nu))
  xs = [x]
  for j in range(N):
    t = j * dt
    k = int(np.clip(np.searchsorted(tau, t, side='right') - 1, 0, N - 1))
    pose = x[qo]
    pred = pose + dt * x[task.model.nq + qo]
    c, s = np.cos(pred[2]), np.sin(pred[2])
    p1 = interp(t + dt)
    wd1 = pred[:2] + np.array([c * p1[0] - s * p1[1], s * p1[0] + c * p1[1]])
    c0, s0 = np.cos(pose[2]), np.sin(pose[2])
    Fw = np.array([c0 * Fb[k, 0] - s0 * Fb[k, 1], s0 * Fb[k, 0] + c0 * Fb[k, 1]])
    u = np.clip((wd1 - x[qp]) / dt + Fw / kv, nlp.u_lb, nlp.u_ub)
    us[j] = u
    with jax.default_device(jax.devices('cpu')[0]):
      x = np.asarray(step(jp.asarray(x), jp.asarray(u)))
    xs.append(x)
  return us, np.asarray(xs)


def plan_controls(nlp: ModeNLP, X, W, task_name, seed, track=False):
  """Controls returned to the harness + the honest judge of the OTHER execution mode (for the record):
  track=False (default, the method as published): the plan's own commands, resampled to the fixed dt grid;
  track=True: the closed-loop true-law tracker of track_plan (recorded open-loop).  Returns (us, info_extra)."""
  import time as _t
  import bl_common as C
  t0 = _t.perf_counter()
  us_ol = nlp.to_task_controls(X, W)
  us_tr, _ = track_plan(nlp, X, W)
  other = us_ol if track else us_tr
  j = C.judge(task_name, seed, other, task=nlp.task, fine=True)
  tag = 'alt_openloop' if track else 'alt_tracked'
  extra = {f'{tag}_r': float(j['r']), f'{tag}_success': bool(j['success']), f'{tag}_robust': bool(j.get('robust')),
           f'{tag}_r_half': float(j.get('r_half', np.nan)), 'execution': 'tracked' if track else 'openloop',
           'exec_s': _t.perf_counter() - t0}
  return (us_tr if track else us_ol), extra
