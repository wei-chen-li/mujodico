"""Closure term (HANDOFF_closure.md section 4): a smooth, distance-weighted Ferrari-Canny epsilon metric over the
robot geoms that the model's contact list pairs with each free object.  One implementation shared by the kinematic
check (closure_kin.py), the single-shooting harness (closure_ssqn.py), the PLF-V stage-cost patch (closure_patch.py)
and the plan checker (plan_check.py).

Per object o with robot geoms I_o (reach_patch.reach_spec: contact list + Q, nothing task-specific):

  p_i  geom centre, c_o object COM (forward kinematics)
  y_i  = c_o + g (x_i - c_o)         geometric blur; tier A0/A1: g = 0 (object = a blob at its COM)
  n_i  = unit(y_i - p_i)              push direction on the object
  d_i  gap (A0: |p_i - c_o| - r_i - rho_o, clipped at 0; A1/A2: the MJX pair distance, clipped)
  a_i  = l^2 / (l^2 + d_i^2)          activation, heavy tail
  h_i(u) = support of the unit friction cone around n_i (half angle atan(mu_i)) in direction u
           (closed form: 1 inside the cone, cos(angle(u, n_i) - theta) outside; the 3D analogue of the toy's two
           planar edges -- the cone has no tangent basis to choose, unlike a 4-edge pyramid)
  h_o(u) = sum_i a_i tc softplus(h_i(u) / tc)
  q_o  = -ts log mean_{u in D} exp(-h_o(u) / ts)      soft worst direction over a fixed direction set D
  s_o  = q_o / (q_o + q_ref)                           in [0, 1)

  l_clos(x) = w sum_o omega_o(x) (1 - s_o(x))           omega: W1 = 1, W2 = e_o(x) / e_o(x0)

Wrench mode (dirs='wrench'): 6D directions u = (u_f, u_t); a contact at r_i (A0: c_o + rho_o unit(p_i - c_o))
reaches u_f . e + u_t . (r_i x e) / rho_o = e . v,  v = u_f + (u_t x r_i) / rho_o, so h_i = |v| cone_support(v / |v|).
'lift' mode (ablation, task-directed): D = {+z} only.
"""
import os, sys
import numpy as np
import jax
import jax.numpy as jp
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
from mujodico import mjx
import reach_patch as RP


# ----------------------------------------------------------------------------------------------- direction sets
def dirs3(n=26):
  """n = 26: axes, face diagonals, cube corners; 14: axes + corners; else a Fibonacci sphere of n points."""
  if n in (14, 26):
    v = [np.array(c, float) for c in np.ndindex(3, 3, 3)]
    v = [c - 1 for c in v if np.any(c != 1)]
    if n == 14:
      v = [c for c in v if np.count_nonzero(c) in (1, 3)]
    v = np.array(v)
  else:
    i = np.arange(n) + 0.5
    ph = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    v = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)
  return v / np.linalg.norm(v, axis=1, keepdims=True)


def dirs6(n=76):
  """12 signed axes + a deterministic quasi-uniform set on S^5 (Halton + Box-Muller; fixed, not resampled)."""
  ax = np.concatenate([np.eye(6), -np.eye(6)])
  m = n - 12
  def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
      f /= b; r += f * (i % b); i //= b
    return r
  P = np.array([[halton(i + 1, b) for b in (2, 3, 5, 7, 11, 13)] for i in range(m)])
  z = np.sqrt(-2 * np.log(np.clip(P[:, :3], 1e-9, 1))) [:, :, None] * np.stack(
      [np.cos(2 * np.pi * P[:, 3:]), np.sin(2 * np.pi * P[:, 3:])], -1)
  g = z.reshape(m, 6)
  g /= np.linalg.norm(g, axis=1, keepdims=True)
  return np.concatenate([ax, g])


# ----------------------------------------------------------------------------------------------- model spec
def _geom_radius(m, g):
  t = int(m.geom_type[g]); s = m.geom_size[g]
  if t == mujoco.mjtGeom.mjGEOM_SPHERE or t == mujoco.mjtGeom.mjGEOM_CAPSULE:
    return float(s[0])
  if t == mujoco.mjtGeom.mjGEOM_BOX:
    return float(min(s))
  if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
    return float(min(s[0], s[1]))
  if t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
    return float(min(s))
  return float(m.geom_rbound[g])


def spec(task):
  """Objects and their robot geoms from the contact list (reach_patch.reach_spec), plus radii, friction, rho_o."""
  m = task.model
  mm, geoms, hb, info = RP.reach_spec(task)
  d = jax.jit(mjx.fwd_position)(mm, mjx.make_data(mm, impl='jax'))
  pairs = np.asarray(d._impl.contact.geom)
  gb = m.geom_bodyid
  objs = sorted({h[0] for h in hb})
  O = []
  for o in objs:
    gi = [g for g, h in zip(geoms, hb) if h[0] == o]
    partner = {}
    pair_idx = {}
    for k, (g1, g2) in enumerate(pairs):
      for gr, go in ((g1, g2), (g2, g1)):
        if int(gr) in gi and RP._free_root(m, int(gb[go])) == o:
          partner.setdefault(int(gr), []).append(int(go)); pair_idx.setdefault(int(gr), []).append(k)
    og = sorted({p for g in gi for p in partner[g]})
    rho = min(_geom_radius(m, g) for g in og)
    mu = [max(float(m.geom_friction[g, 0]), max(float(m.geom_friction[p, 0]) for p in partner[g])) for g in gi]
    r = [_geom_radius(m, g) for g in gi]
    O.append(dict(body=o, name=m.body(o).name, geoms=gi, r=r, mu=mu, rho=rho, obj_geoms=og,
                  pair_idx=[pair_idx[g] for g in gi], pair_gr_first=[[int(pairs[k][0]) == g for k in pair_idx[g]] for g in gi]))
  return mm, O, info


# ----------------------------------------------------------------------------------------------- the score
def cone_support(u, n, tan_th, eps=1e-9, ta=0.02):
  """Support of the unit-force friction cone around unit n (half angle theta = atan(mu)) in unit direction u.
  1 when u is inside the cone, cos(phi - theta) outside (phi = angle(u, n)); the kink at phi = theta smoothed by a
  softplus of width ta (rad)."""
  c = jp.sum(u * n, -1)
  s = jp.sqrt(jp.maximum(jp.sum(u * u, -1) - c ** 2, 0.0) + eps)
  phi = jp.arctan2(s, c)
  th = jp.arctan(tan_th)
  return jp.cos(ta * jax.nn.softplus((phi - th) / ta))


class Closure:
  """Builds jit-able functions of the full state x (qpos first): scores(x, ell, g) -> s per object, and the cost.

  tier: 'A0' kinematic gap; 'A1' MJX pair distance (collision inside the cost); 'A2' as A1 with the blur g used.
  dirs: 'force' (26 3D directions, or ndir), 'wrench' (6D), 'lift' (+z only, ablation).
  obj: 'uniform' (W1) or 'err' (W2: object's own stage-cost error / its value at x0)."""

  def __init__(self, task, tier='A0', dirs='force', ndir=26, obj='uniform', tc=0.1, ts=0.05, qref=0.3, ta=0.02, softmin='mean'):
    self.task = task; m = task.model; self.softmin = softmin
    self.mm, self.O, self.info = spec(task)
    self.tier, self.mode, self.objw = tier, dirs, obj
    self.tc, self.ts, self.qref, self.ta = tc, ts, qref, ta
    self.nq = m.nq
    self.d0 = mjx.make_data(self.mm, impl='jax')
    if dirs == 'wrench':
      self.D = jp.asarray(dirs6(max(ndir, 24) if ndir != 26 else 76))
    elif dirs == 'lift':
      self.D = jp.asarray(np.array([[0.0, 0.0, 1.0]]))
    else:
      self.D = jp.asarray(dirs3(ndir))
    G = sum(len(o['geoms']) for o in self.O)
    self.gi = jp.asarray([g for o in self.O for g in o['geoms']], int)
    self.oi = np.concatenate([[k] * len(o['geoms']) for k, o in enumerate(self.O)]).astype(int)
    self.oij = jp.asarray(self.oi)
    self.bi = jp.asarray([o['body'] for o in self.O], int)
    self.r = jp.asarray([r for o in self.O for r in o['r']])
    self.mu = jp.asarray([mu for o in self.O for mu in o['mu']])
    self.rho = jp.asarray([o['rho'] for o in self.O])
    self.nO = len(self.O); self.G = G
    # A1/A2: contact-list rows (and which side is the robot geom) per robot geom (first pair only; pads are spheres
    # with one partner geom on the gripper tasks)
    self.pk = jp.asarray([o['pair_idx'][j][0] for o in self.O for j in range(len(o['geoms']))], int)
    self.pfirst = jp.asarray([o['pair_gr_first'][j][0] for o in self.O for j in range(len(o['geoms']))])
    # W2: object stage-cost error from Q restricted to the object's free joint
    if obj == 'err':
      Q = np.asarray(task.Q); nx = Q.shape[0]; Qo = []
      for o in self.O:
        mask = np.zeros(nx)
        for j in range(m.njnt):
          if RP._free_root(m, int(m.jnt_bodyid[j])) == o['body']:
            a = m.jnt_qposadr[j]; n = {0: 7, 1: 4, 2: 1, 3: 1}[int(m.jnt_type[j])]
            mask[a:a + n] = 1
        Qo.append(Q * np.outer(mask, mask))
      self.Qo = [jp.asarray(q) for q in Qo]
      self.goal = jp.asarray(task.x_goal); self.qidx = task.quaternion_w_idxs
      from mujodico.examples.methods import util
      self._util = util
      x0 = jp.asarray(task.x_0)
      self.e0 = jp.asarray([max(float(util.state_cost(q, self.goal, x0, self.qidx)), 1e-6) for q in self.Qo])

  # ---- geometry
  def _geom(self, x):
    q = jp.asarray(x[:self.nq])
    if self.tier == 'A0':
      d = mjx.kinematics(self.mm, self.d0.replace(qpos=q))
      p = d.geom_xpos[self.gi]; c = d.xipos[self.bi][self.oij]
      dist = jp.linalg.norm(p - c, axis=-1) - self.r - self.rho[self.oij]
      xcl = None
    else:
      d = mjx.fwd_position(self.mm, self.d0.replace(qpos=q))
      p = d.geom_xpos[self.gi]; c = d.xipos[self.bi][self.oij]
      ct = d._impl.contact
      dist = ct.dist[self.pk]
      nrm = ct.frame[self.pk][:, 0, :]                 # from geom1 to geom2
      pos = ct.pos[self.pk]
      sgn = jp.where(self.pfirst, 1.0, -1.0)[:, None]  # +: robot geom is geom1 -> object surface at pos + n dist/2
      xcl = pos + sgn * nrm * dist[:, None] / 2
    return p, c, dist, xcl

  def force_rows(self, trans_contacts):
    """F2: per robot geom (self.gi order), a 0/1 row selector G (G @ cf = that geom's normal impulse) from the lifted
    contact-force layout (transcriptions._extract_contact_indices order = the contact list order)."""
    from mujodico.trajopt._src import transcriptions as trx
    ncf = sum((2 * (c.dim - 1) if c.type == trx._Contact.Type.PYRAMIDAL else 1) for c in trans_contacts)
    G = np.zeros((self.G, ncf))
    j = 0
    for o in self.O:
      for pidx in o['pair_idx']:
        for k in pidx:
          c = trans_contacts[k]
          G[j, c.cf_index:c.cf_index + (2 * (c.dim - 1) if c.type == trx._Contact.Type.PYRAMIDAL else 1)] = 1.0
        j += 1
    self.Gf = jp.asarray(G)
    m = self.task.model
    self.Fw = jp.asarray([float(m.body_subtreemass[o['body']]) * float(np.linalg.norm(m.opt.gravity)) * float(m.opt.timestep)
                          for o in self.O])   # object weight impulse per step (N s): the default N_ref
    return self.Gf

  def scores(self, x, ell, g=0.0, N=None, beta=0.0, nref_mult=1.0):
    """closure score s_o (nO,) and per-geom activations a_i (G,)."""
    p, c, dist, xcl = self._geom(x)
    d = jp.maximum(dist, 0.0)
    a = ell ** 2 / (ell ** 2 + d ** 2)
    if N is not None:   # F2 force-aware activation: a_i = (1 - beta) a_dist + beta N_i / (N_i + N_ref)
      nref = nref_mult * self.Fw[self.oij]
      Np = jp.maximum(N, 0.0)
      a = (1.0 - beta) * a + beta * Np / (Np + nref)
    if xcl is not None and self.tier == 'A2':
      y = c + g * (xcl - c)
    else:
      y = c
    v = y - p
    n = v / jp.sqrt(jp.sum(v * v, -1, keepdims=True) + 1e-12)
    if self.mode == 'wrench':
      rr = self.rho[self.oij][:, None]
      r_arm = (xcl - c) if xcl is not None else rr * (p - c) / jp.sqrt(jp.sum((p - c) ** 2, -1, keepdims=True) + 1e-12)
      uf, ut = self.D[:, :3], self.D[:, 3:]                          # (K, 3)
      vv = uf[:, None, :] + jp.cross(ut[:, None, :], r_arm[None]) / rr[None]   # (K, G, 3)
      nv = jp.sqrt(jp.sum(vv * vv, -1) + 1e-12)
      h = nv * cone_support(vv / nv[..., None], n[None], self.mu[None], ta=self.ta)
    else:
      h = cone_support(self.D[:, None, :], n[None], self.mu[None], ta=self.ta)  # (K, G)
    contrib = a[None] * self.tc * jax.nn.softplus(h / self.tc)                   # (K, G)
    H = jax.ops.segment_sum(contrib.T, self.oij, num_segments=self.nO).T         # (K, nO)
    K = self.D.shape[0]
    if self.softmin == 'lse':
      # 2026-11-24 fix: plain log-sum-exp is a lower bound on min_u H, so directions nobody can push in pull q below 0
      # (no +ts log K offset, which gave one contact s ~ 0.17-0.33); clipped smoothly at 0
      qr = -self.ts * jax.scipy.special.logsumexp(-H / self.ts, axis=0)
      q = self.ts * jax.nn.softplus(qr / self.ts)
    else:
      q = -self.ts * (jax.scipy.special.logsumexp(-H / self.ts, axis=0) - jp.log(K))
    s = q / (q + self.qref)
    return s, a

  def weights(self, x):
    if self.objw == 'err':
      e = jp.stack([self._util.state_cost(q, self.goal, x, self.qidx) for q in self.Qo])
      return e / self.e0
    return jp.ones(self.nO)

  def cost(self, x, w, ell, g=0.0, N=None, beta=0.0, nref_mult=1.0):
    s, _ = self.scores(x, ell, g, N=N, beta=beta, nref_mult=nref_mult)
    return w * jp.sum(self.weights(x) * (1.0 - s))


def from_env(task):
  """Closure built from CLOSURE_* environment variables (patch / scripts)."""
  E = os.environ.get
  return Closure(task, tier=E('CLOSURE_TIER', 'A0'), dirs=E('CLOSURE_DIRS', 'force'), ndir=int(E('CLOSURE_NDIR', '26')),
                 obj=E('CLOSURE_OBJ', 'uniform'), tc=float(E('CLOSURE_TC', '0.1')), ts=float(E('CLOSURE_TS', '0.05')),
                 qref=float(E('CLOSURE_QREF', '0.3')), softmin=E('CLOSURE_SOFTMIN', 'mean'))
