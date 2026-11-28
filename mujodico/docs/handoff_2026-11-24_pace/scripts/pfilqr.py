"""Per-face candidate contact forces for grasp discovery at a distance (prototype, 2026-11-24 PACE session).

Problem (handoff_2026-11-23_bench §5.7): the smoothed law's far field is push-only along the NEAREST-feature normal, so a
gripper above an object can only push it down; a pinch (opposing side normals + friction) has no representative until
the pads are already beside the object.  Free virtual forces (object moves without the robot -> juggling) and adhesion
(pulling -> suction from the top) failed.

Model (generic: candidates come from the contact list and the object's box geometry):
  candidates  c = (robot geom g, object box geom o, face (axis a, sign s)) for every robot-object pair in MJX's contact
              list and all 6 faces of o
  point       p_c = the point of face c's rectangle closest to g's centre (world frame)
  forces      lambda_c in R^4_+ on the pyramid edges e_k = (-n_c + mu t_k)/sqrt(1+mu^2), t_k in {+-t1, +-t2}:
              push-only with friction (HARD cone, no pulling).  F_c = sum_k lambda_ck e_k acts on o's body at p_c and
              -F_c on g's body at p_c (the robot carries what it moves); applied as qfrc_applied inside a smoothed MJX step
  price       w (phi_c + delta) |lambda_c|^2, phi_c = max(|p_g - p_c| - r_g, 0) (gap to the face patch); its x-lambda
              cross term pulls g onto the face whose force the plan uses.  A lift needs two opposing side faces -> pinch.
  schedule    w in --ws at smoothing --vsig, then lambda := 0 and the plain smoothing ladder --sigs (as vfilqr.py)
True-law read-outs use the real controls only.

usage: python pfilqr.py <Task> <a:b> <label> <out.jsonl> [--ws 1,10,100,1000] [--vsig 1] [--sigs 1,0.1,0.01,1e-3]
       [--delta 0.005] [--vmax 3] [--iters 150] [--ro-every 5] [--stop 0.003] [--faces all|side] [--verbose 1|2]
       [--save-dir DIR]
"""
import os, sys, json, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts')
SC = os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts')
sys.path.insert(0, HERE); sys.path.insert(0, BENCH); sys.path.insert(0, SC)
import numpy as np, jax, jax.numpy as jp, mujoco
jax.config.update('jax_enable_x64', True)
import bench_tasks as T
from reloc_lms import LMS_KW
from simtools import sim_true, metric
from ilqr import boxqp, opt
from mujodico import mjx
from mujodico.mjx._src import support
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
from reach_patch import _robot_bodies, _free_root


def _start_blocked(task, gr_r, go, a, s, h, ftol=0.002):
  """True if face (a, s) of box geom go rests on a non-robot body at the start state (MuJoCo C contacts at x0: point on
  the face, normal along the face normal, clearance < the pad diameter 2 r)."""
  m = task.model; d = mujoco.MjData(m)
  d.qpos[:] = task.x_0[:m.nq]; d.qvel[:] = task.x_0[m.nq:m.nq + m.nv]; mujoco.mj_forward(m, d)
  robot = _robot_bodies(m); bo = int(m.geom_bodyid[go])
  R = d.geom_xmat[go].reshape(3, 3); c = d.geom_xpos[go]; nf = R[:, a]
  for i in range(d.ncon):
    ct = d.contact[i]; b1, b2 = int(m.geom_bodyid[ct.geom1]), int(m.geom_bodyid[ct.geom2])
    if bo not in (b1, b2):
      continue
    other = b2 if b1 == bo else b1
    if other == bo or other in robot:
      continue
    loc = R.T @ (np.asarray(ct.pos) - c)
    if s * loc[a] > h[a] - ftol and abs(float(np.dot(nf, ct.frame[:3]))) > 0.7 and ct.dist < 2 * gr_r:
      return True
  return False


def candidates(task, faces='all'):
  """Per-face candidates: list of dicts (robot geom, robot body, object geom, object body, axis, sign, half sizes, mu, r)."""
  m = task.model
  mm = mjx.put_model(m, impl='jax', contact_approximation=task.contact_approx, contact_smoothing=task.contact_smoothing)
  d = jax.jit(mjx.fwd_position)(mm, mjx.make_data(mm, impl='jax'))
  pairs = np.asarray(d._impl.contact.geom)
  robot = _robot_bodies(m)
  out = []; seen = set()
  for g1, g2 in pairs:
    for gr, go in ((int(g1), int(g2)), (int(g2), int(g1))):
      br, bo = int(m.geom_bodyid[gr]), int(m.geom_bodyid[go])
      if br in robot and _free_root(m, bo) is not None and m.geom_type[go] == mujoco.mjtGeom.mjGEOM_BOX and (gr, go) not in seen:
        seen.add((gr, go))
        mu = float(max(m.geom_friction[gr][0], m.geom_friction[go][0]))
        for a in range(3):
          for s in (-1.0, 1.0):
            if faces == 'side' and a == 2:   # (test only: assumes z is up; 'blocked' is the generic rule)
              continue
            rr = float(m.geom_size[gr][0]) if m.geom_type[gr] == mujoco.mjtGeom.mjGEOM_SPHERE else 0.0
            if faces == 'drop0' and _start_blocked(task, max(rr, 0.003), go, a, s, np.asarray(m.geom_size[go], float)):
              continue
            out.append(dict(gr=gr, br=br, go=go, bo=bo, a=a, s=s, h=np.asarray(m.geom_size[go], float), mu=mu, r=rr))
  return mm, out


class PFILQR:
  def __init__(self, task, delta=0.005, vmax=3.0, faces='all', kappa=0.1, ftol=0.002, excl=0.0, excl_eps=1e-4):
    self.t = t = task
    lms = IppasLiftedMultipleShooting(t, **dict(LMS_KW)); trans = lms.transcription
    self.base = trans.contact_smoothing
    m = t.model; N, nu = t.horizon, t.nu; nq = m.nq
    mm, C = candidates(t, 'all' if faces in ('blocked', 'blocked0') else faces); self.C = C; nc = len(C)
    nl = 4 * nc; nua = nu + nl
    self.N, self.nu, self.nua, self.nc = N, nu, nua, nc
    q = t.quaternion_w_idxs
    Q, Qf, R, g, ur = map(jp.asarray, (t.Q, t.Qf, t.R, t.x_goal, t.u_ref)); x0 = jp.asarray(t.x_0)
    lb0, ub0 = (np.asarray(b, float) for b in t.u_bounds)
    mobj = np.array([m.body_subtreemass[c['bo']] for c in C]) if nc else np.zeros(0)
    vm = np.repeat(vmax * mobj * 9.81, 4)
    self.lb_v = jp.asarray(np.concatenate([lb0, np.zeros(nl)])); self.ub_v = jp.asarray(np.concatenate([ub0, vm]))
    self.lb_0 = jp.asarray(np.concatenate([lb0, np.zeros(nl)])); self.ub_0 = jp.asarray(np.concatenate([ub0, np.zeros(nl)]))
    gr = jp.asarray([c['gr'] for c in C], int); go = jp.asarray([c['go'] for c in C], int)
    br = jp.asarray([c['br'] for c in C], int); bo = jp.asarray([c['bo'] for c in C], int)
    ax = np.array([c['a'] for c in C], int); sg = jp.asarray([c['s'] for c in C])
    hs = jp.asarray(np.stack([c['h'] for c in C])); mus = jp.asarray([c['mu'] for c in C]); rs = jp.asarray([c['r'] for c in C])
    onehot = jp.asarray(np.eye(3)[ax]); t1h = jp.asarray(np.eye(3)[(ax + 1) % 3]); t2h = jp.asarray(np.eye(3)[(ax + 2) % 3])
    dmake = mjx.make_data(mm, impl='jax')
    ffm_v = float(LMS_KW['far_field_margin'])
    # blocked faces (faces='blocked'): environment contacts of each candidate's object = contact-list pairs between the
    # object body and a geom that is neither robot nor the object; a face whose clearance (min distance of the env
    # contacts lying on it) is below the pad diameter gets kappa * blockage added to its gap
    d00 = jax.jit(mjx.fwd_position)(mm, dmake)
    cg = np.asarray(d00._impl.contact.geom); robot = _robot_bodies(m)
    envmask = np.zeros((nc, len(cg)), bool)
    for ci, c in enumerate(C):
      for i, (a_, b_) in enumerate(cg):
        ba, bb = int(m.geom_bodyid[a_]), int(m.geom_bodyid[b_])
        if (ba == c['bo'] and bb != c['bo'] and bb not in robot) or (bb == c['bo'] and ba != c['bo'] and ba not in robot):
          envmask[ci, i] = True
    envmask = jp.asarray(envmask); use_block = faces == 'blocked'
    use_block0 = faces == 'blocked0'   # blockage evaluated ONCE at the start state (no ghost bootstrap: lifting the
                                       # object with ghost forces must not unblock the face it rests on)

    def blockage(dd, Ro, co):
      cpos = dd._impl.contact.pos; cdist = dd._impl.contact.dist
      loc = jp.einsum('cji,cnj->cni', Ro, cpos[None, :, :] - co[:, None, :])      # (nc, ncon, 3) in each object frame
      la = jp.sum(loc * onehot[:, None, :], -1) * sg[:, None]
      ha = jp.sum(hs * onehot, -1)
      nw = jp.einsum('cij,cj->ci', Ro, onehot)                                     # face axis (world)
      align = jp.abs(jp.einsum('ci,ni->cn', nw, dd._impl.contact.frame[:, 0, :])) > 0.7   # contact normal along the face normal
      on = envmask & (la > ha[:, None] - ftol) & align
      clear = jp.min(jp.where(on, cdist[None, :], 1.0), 1)
      return jp.clip((2 * rs - clear) / (2 * rs + 1e-9), 0.0, 1.0)

    def geom(dd):
      """per candidate: contact point p, outward normal n, tangents t1 t2, gap phi."""
      Ro = dd.geom_xmat[go].reshape(nc, 3, 3); co = dd.geom_xpos[go]; pg = dd.geom_xpos[gr]
      loc = jp.einsum('cji,cj->ci', Ro, pg - co)                     # pad centre in the object geom frame
      ql = jp.clip(loc, -hs, hs)
      ql = ql * (1 - onehot) + onehot * (sg[:, None] * hs)            # onto face (a, s), clamped to its rectangle
      p = co + jp.einsum('cij,cj->ci', Ro, ql)
      n = jp.einsum('cij,cj->ci', Ro, onehot) * sg[:, None]
      t1 = jp.einsum('cij,cj->ci', Ro, t1h); t2 = jp.einsum('cij,cj->ci', Ro, t2h)
      phi = jp.maximum(jp.linalg.norm(pg - p, axis=1) - rs, 0.0)
      if use_block:
        phi = phi + kappa * blockage(dd, Ro, co)
      elif use_block0:
        phi = phi + kappa * block0
      return p, n, t1, t2, phi

    def qfrc_of(dd, lam):
      p, n, t1, t2, _ = geom(dd)
      k = 1.0 / jp.sqrt(1 + mus ** 2)
      E = jp.stack([(-n + mus[:, None] * t1), (-n - mus[:, None] * t1), (-n + mus[:, None] * t2), (-n - mus[:, None] * t2)], 1) * k[:, None, None]
      F = jp.einsum('cke,ck->ce', E, lam.reshape(nc, 4))              # force on the object at p
      def one(pc, Fc, bo_, br_):
        jo, _ = support.jac(mm, dd, pc, bo_); jr, _ = support.jac(mm, dd, pc, br_)
        return (jo - jr) @ Fc
      return jp.sum(jax.vmap(one)(p, F, bo, br), 0)

    def f(x, ua, eps):
      dd = mjx.fwd_position(mm, dmake.replace(qpos=x[:nq], qvel=x[nq:nq + m.nv]))
      qf = qfrc_of(dd, ua[nu:]) if nc else jp.zeros(m.nv)
      me = mm.replace(opt=mm.opt.replace(_impl=mm.opt._impl.replace(contact_smoothing=eps, contact_far_field_margin=ffm_v)))
      d2 = mjx.step(me, dmake.replace(qpos=x[:nq], qvel=x[nq:nq + m.nv], ctrl=ua[:nu], qfrc_applied=qf))
      return jp.concatenate([d2.qpos, d2.qvel, d2.act])

    if use_block0:
      dd0 = jax.jit(mjx.fwd_position)(mm, dmake.replace(qpos=x0[:nq], qvel=x0[nq:nq + m.nv]))
      block0 = blockage(dd0, dd0.geom_xmat[go].reshape(nc, 3, 3), dd0.geom_xpos[go])
      print('start-state blocked candidates:', [f"{m.geom(C[i]['gr']).name}/{'xyz'[C[i]['a']]}{'+' if C[i]['s'] > 0 else '-'}"
                                               for i in np.flatnonzero(np.asarray(block0) > 0.5)], flush=True)
    else:
      block0 = None

    def phis(x):
      dd = (mjx.fwd_position if use_block else mjx.kinematics)(mm, dmake.replace(qpos=x[:nq]))
      return geom(dd)[4]

    # one face per robot geom: pairs of candidates of the same robot geom; residual sqrt(excl (N_a N_b + eps)), N = total
    # edge load of a candidate (a sphere touching an edge is ONE contact; loading two faces' cones double-counts it)
    pa = [(i, j) for i in range(nc) for j in range(i + 1, nc) if C[i]['gr'] == C[j]['gr'] and C[i]['go'] == C[j]['go']]
    pa_i = jp.asarray([p_[0] for p_ in pa], int); pa_j = jp.asarray([p_[1] for p_ in pa], int); npa = len(pa)
    self.npairs_excl = npa

    def vres(x, ua, w):   # w = [gap weight, plain weight rho]: price w0 (phi + delta) |lam|^2 + rho |lam|^2
      s = jp.sqrt(w[0] * (phis(x) + delta) + w[1])
      r = (ua[nu:].reshape(nc, 4) * s[:, None]).ravel()
      if excl > 0 and npa:
        Nl = ua[nu:].reshape(nc, 4).sum(1)
        r = jp.concatenate([r, jp.sqrt(excl * (Nl[pa_i] * Nl[pa_j] + excl_eps))])
      return r

    lx = lambda x: util.state_cost(Q, g, x, q)
    lu = lambda ua: util.control_cost(R, ur, ua[:nu])
    lN = lambda x: util.state_cost(Qf, g, x, q)

    def cost(X, U, w):
      r = jax.vmap(vres, (0, 0, None))(X[:-1], U, w)
      return jax.vmap(lx)(X[:-1]).sum() + jax.vmap(lu)(U).sum() + jp.sum(r * r) + lN(X[-1])

    def roll(U, eps, w):
      def step(x, ua):
        xn = f(x, ua, eps); return xn, xn
      _, Xs = jax.lax.scan(step, x0, U)
      X = jp.concatenate([x0[None], Xs]); return X, cost(X, U, w)

    def fwd(X, U, k, K, alpha, eps, w, lb, ub):
      def step(xh, inp):
        x, u, kk, KK = inp
        uh = jp.clip(u + alpha * kk + KK @ (xh - x), lb, ub)
        xn = f(xh, uh, eps)
        return xn, (xn, uh)
      _, (Xs, Us) = jax.lax.scan(step, x0, (X[:-1], U, k, K))
      Xn = jp.concatenate([x0[None], Xs]); return Xn, Us, cost(Xn, Us, w)

    def lin(X, U, eps, w):
      A, B = jax.vmap(jax.jacfwd(f, argnums=(0, 1)), (0, 0, None))(X[:-1], U, eps)
      r = jax.vmap(vres, (0, 0, None))(X[:-1], U, w)
      Jx, Ju = jax.vmap(jax.jacfwd(vres, argnums=(0, 1)), (0, 0, None))(X[:-1], U, w)
      lxv = jax.vmap(jax.grad(lx))(X[:-1]) + 2 * jp.einsum('kri,kr->ki', Jx, r)
      lxx = jax.vmap(jax.hessian(lx))(X[:-1]) + 2 * jp.einsum('kri,krj->kij', Jx, Jx)
      luv = jax.vmap(jax.grad(lu))(U) + 2 * jp.einsum('kri,kr->ki', Ju, r)
      luu = jax.vmap(jax.hessian(lu))(U) + 2 * jp.einsum('kri,krj->kij', Ju, Ju)
      lux = 2 * jp.einsum('kri,krj->kij', Ju, Jx)
      return A, B, lxv, lxx, luv, luu, lux, jax.grad(lN)(X[-1]), jax.hessian(lN)(X[-1])

    def bwd(U, Lin, lam, lb, ub):
      A, B, lxv, lxx, luv, luu, lux, vx, vxx = Lin
      def step(carry, inp):
        Vx, Vxx = carry
        a, b, lxk, lxxk, luk, luuk, luxk, u = inp
        Qx = lxk + a.T @ Vx; Qu = luk + b.T @ Vx
        Qxx = lxxk + a.T @ Vxx @ a; Quu = luuk + b.T @ Vxx @ b; Qux = luxk + b.T @ Vxx @ a
        H = 0.5 * (Quu + Quu.T) + lam * jp.eye(nua)
        k, K = boxqp(H, Qu, Qux, lb - u, ub - u)
        Vx_n = Qx + K.T @ Quu @ k + K.T @ Qu + Qux.T @ k
        Vxx_n = Qxx + K.T @ Quu @ K + K.T @ Qux + Qux.T @ K
        return (Vx_n, 0.5 * (Vxx_n + Vxx_n.T)), (k, K, k @ Qu, k @ Quu @ k)
      _, (k, K, d1, d2) = jax.lax.scan(step, (vx, vxx), (A, B, lxv, lxx, luv, luu, lux, U), reverse=True)
      ok = jp.all(jp.isfinite(k)) & jp.all(jp.isfinite(K))
      return k, K, jp.sum(d1), jp.sum(d2), ok

    self.roll = jax.jit(roll); self.fwd = jax.jit(fwd); self.lin = jax.jit(lin); self.bwd = jax.jit(bwd)
    self.phis = jax.jit(jax.vmap(phis)); self.f = jax.jit(f)
    self.grip_idx = [i for i in range(nu) if 'grip' in m.actuator(i).name]

  def true_metric(self, U):
    X = sim_true(self.t, np.asarray(U)[:, :self.nu])
    return metric(self.t, X[-1]) if np.isfinite(X).all() else float('inf')

  def usage(self, X, U):
    """which candidates carry force: (sum of |lambda| over time, min gap while loaded) per candidate, top 6."""
    L = np.asarray(U)[:, self.nu:].reshape(self.N, self.nc, 4).sum(2)
    P = np.asarray(self.phis(X))[:-1]
    tot = L.sum(0); top = np.argsort(-tot)[:6]
    m = self.t.model
    return [(m.geom(self.C[c]['gr']).name, 'xyz'[self.C[c]['a']] + ('+' if self.C[c]['s'] > 0 else '-'), round(float(tot[c]), 2),
             round(float(P[L[:, c] > 1e-3 * max(tot[c], 1e-12), c].min()) if (L[:, c] > 1e-3 * max(tot[c], 1e-12)).any() else -1, 4))
            for c in top if tot[c] > 0]

  def solve(self, U0, ws, vsig, sigs, iters, alphas=(1, 0.5, 0.25, 0.1, 0.03, 0.01), ro_every=5, stop=0.003, verbose=1, rhos=()):
    U = jp.asarray(U0, float); best = dict(r=self.true_metric(U), U=np.asarray(U).copy(), at=('start', 0))
    log = []; tot = 0; tic = time.time()
    # gap ladder, then (exactification) plain price rho on |lam| with the last gap weight, then lam := 0 + smoothing ladder
    phases = ([(vsig, (w, 0.0), self.lb_v, self.ub_v) for w in ws] + [(vsig, (ws[-1], r), self.lb_v, self.ub_v) for r in rhos]
              + [(s, (0.0, 0.0), self.lb_0, self.ub_0) for s in sigs])
    for s, w, lb, ub in phases:
      U = jp.clip(U, lb, ub)
      eps = jp.asarray(self.base * s); wj = jp.asarray(w, float)
      X, J = self.roll(U, eps, wj); J = float(J); lam = 1e-6; it = 0; reason = 'iters'
      while it < iters:
        it += 1; tot += 1
        Lin = self.lin(X, U, eps, wj); accepted = False
        while not accepted:
          k, K, d1, d2, ok = self.bwd(U, Lin, jp.asarray(lam), lb, ub)
          d1, d2 = float(d1), float(d2)
          if not bool(ok):
            lam *= 10; continue
          if abs(d1) < 1e-10 * max(abs(J), 1.0):
            break
          for a in alphas:
            Xn, Un, Jn = self.fwd(X, U, k, K, jp.asarray(a), eps, wj, lb, ub)
            Jn = float(Jn)
            if np.isfinite(Jn) and Jn < J and Jn - J <= 1e-4 * (a * d1 + 0.5 * a * a * d2):
              accepted = True; break
          if accepted:
            X, U, J = Xn, Un, Jn; lam = max(lam / 10.0, 1e-9)
          else:
            lam *= 10
            if lam > 1e10:
              break
        if not accepted:
          reason = 'stalled'; break
        if it % ro_every == 0:
          r = self.true_metric(U)
          if r < best['r']:
            best.update(r=r, U=np.asarray(U).copy(), at=(s, w, it))
          if best['r'] <= stop:
            reason = 'stop'; break
      r = self.true_metric(U)
      if r < best['r']:
        best.update(r=r, U=np.asarray(U).copy(), at=(s, w, it))
      lmax = float(jp.abs(U[:, self.nu:]).max()) if self.nc else 0.0
      plan = float(metric(self.t, np.asarray(X[-1])))
      row = dict(sig=s, w=w, its=it, J=round(J, 4), plan=round(plan, 4), true=round(r, 4), best=round(best['r'], 4),
                 lam_max=round(lmax, 3), used=self.usage(X, U) if self.nc and w[0] > 0 else [], reason=reason,
                 grip=np.round(np.asarray(U)[:, self.grip_idx].min(0), 4).tolist(),
                 t=round(time.time() - tic, 1))
      log.append(row)
      if getattr(self, 'phase_dir', None):   # controls of every phase (real controls only, for --from-us hand-offs)
        os.makedirs(self.phase_dir, exist_ok=True)
        np.savez(os.path.join(self.phase_dir, f'phase{len(log):02d}_w{w[0]:g}_r{w[1]:g}_s{s:g}.npz'), us=np.asarray(U)[:, :self.nu],
                 lam=np.asarray(U)[:, self.nu:], X=np.asarray(X))
      if verbose:
        print('  ', json.dumps(row), flush=True)
      if best['r'] <= stop:
        break
    return best, log, tot, time.time() - tic


def main():
  name = sys.argv[1]; a, b = (int(v) for v in sys.argv[2].split(':')); label = sys.argv[3]; out = sys.argv[4]
  ws = [float(v) for v in opt('--ws', '1,10,100,1000', str).split(',')]
  sigs = [float(v) for v in opt('--sigs', '1,0.1,0.01,1e-3', str).split(',') if v and v != 'none']
  vsig = opt('--vsig', 1.0); iters = opt('--iters', 150, int)
  delta = opt('--delta', 0.005); vmax = opt('--vmax', 3.0)
  ro = opt('--ro-every', 5, int); stop = opt('--stop', 0.003); faces = opt('--faces', 'all', str)
  rhos = [float(v) for v in opt('--rhos', '', str).split(',') if v]
  verbose = opt('--verbose', 1, int)
  save = opt('--save-dir', os.path.join(HERE, '..', 'results', 'plans'), str)
  for seed in range(a, b):
    t = T.TASKS[name](seed); S = PFILQR(t, delta=delta, vmax=vmax, faces=faces, excl=opt('--excl', 0.0))
    pdir = opt('--phase-dir', None, str)
    S.phase_dir = pdir.format(seed=seed) if pdir else None
    print(f'{name} seed {seed}: {S.nc} candidates, nua {S.nua}, exclusivity pairs {S.npairs_excl}', flush=True)
    U0 = np.zeros((t.horizon, S.nua))
    best, log, tot, dt = S.solve(U0, ws, vsig, sigs, iters, ro_every=ro, stop=stop, verbose=verbose, rhos=rhos)
    row = dict(task=name, label=label, seed=seed, true_goal=best['r'], true_ok=bool(best['r'] < 0.01), ws=ws, vsig=vsig,
               sigs=sigs, rhos=rhos, delta=delta, vmax=vmax, faces=faces, its=tot, time=dt, best_at=best['at'], log=log)
    print(json.dumps(row), flush=True)
    with open(out, 'a') as fh:
      fh.write(json.dumps(row) + '\n')
    os.makedirs(save, exist_ok=True)
    np.savez(os.path.join(save, f'{label}_{name}_{seed}.npz'), us=best['U'][:, :t.nu], lam=best['U'][:, t.nu:])


if __name__ == '__main__':
  main()
