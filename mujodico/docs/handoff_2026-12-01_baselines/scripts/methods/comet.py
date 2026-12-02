"""CoMET (Li & Chalvatzaki, arXiv 2609.21803): contact-mode ORDER search by batched, budget-limited mode-fixed TO.

Faithful reimplementation (no official code) on this repo's MuJoCo contact-implicit dynamics; see mode_nlp.py for the
mode vocabulary, rules and the mode-fixed NLP, and BL/NOTES_mode_search.md for every deviation.

Algorithm 1 (paper):
  F_0 = all admissible orders with <= s_seed segments            (paper: <= 6 for push-T/box: 2289 / 601 orders)
  evaluate F_0 with budget t_exp, store (J_hat, v_hat)            merit M = J + mu max(v - eps_feas, 0)
  repeat s_max rounds: walk the evaluated orders by increasing M, add UNSEEN orders of N_r(m) (<= r admissible edits,
     segment cap s_cap) until the batch has B orders; evaluate; stop early if no unseen neighbour remains
  re-solve the K_ref best feasible orders (best merit if none feasible) with budget t_ref; return the best refined
     feasible trajectory (lowest J; lowest merit if none is feasible).

Evaluator (paper: GPU-parallel primal-dual proximal AL-DDP, one candidate per CUDA warp, pool of P slots):
  here a jax.vmap'ed proximal augmented-Lagrangian Gauss-Newton over a chunk of `pool` orders at once (CPU or GPU),
  default shooting='gn':
    * multiple-shooting iterate (X, W); EVERYTHING but the box bounds in one AL merit: dynamics defects
      y_d.d + rho/2 |d|^2, mode rows eq y.c + rho/2 |c|^2, ineq PHR 1/(2 rho)(|[y + rho h]_+|^2 - |y|^2);
      exact (quadratic) cost Hessian + Gauss-Newton Hessian of the AL terms
    * stage-structured linear algebra: block-tridiagonal Cholesky over blocks (w_k, x_{k+1}) (nx + nw unknowns per
      block, like the paper's S_k = H_k + rho_k I + A_k^T A_k / mu), proximal / Levenberg-Marquardt term lm*I;
      failed factorisation or no merit decrease -> reject, lm *= 10; full step accepted -> lm *= 0.3
    * W projected onto the box (u bounds, lambda >= 0) after each step
    * parallel line search over alpha in {1, 1/2, ..., 2^-15} (all candidates evaluated at once, vmapped)
    * multiplier update every `al_every` iterations, rho *= rho_growth when the violation did not halve
  t_exp / t_ref = number of such iterations.  Other variants (kept for the record, worse on PushBox2d, see NOTES):
  'multiple' (Riccati SQP step, l1 merit), 'sqp' (Riccati SQP step, AL merit), 'single' (classical AL-iLQR rollout).

opts (paper value in brackets): s_seed (6), s_cap (8), t_exp (300), pool (8192), B (1024), r (2), K_ref (256),
  t_ref (1500), s_max (3), mu (100), eps_feas (1e-3); evaluator: shooting ('gn'), rho0 (1e4), rho_growth (3),
  rho_max (1e7), al_every (10), prox0 (1e-3); time_limit (None, seconds; stops the search loop between chunks, then
  refines what it has); ref_fill (True: top up the refinement set with best-merit infeasible orders).
"""
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(_HERE) not in sys.path:
  sys.path.insert(0, os.path.dirname(_HERE))
from methods import mode_nlp as MN  # noqa: E402

PAPER = dict(s_seed=6, s_cap=8, t_exp=300, pool=8192, B=1024, r=2, K_ref=256, t_ref=1500, s_max=3, mu=100.0,
             eps_feas=1e-3)
DEFAULTS = dict(PAPER, rho0=1e4, rho_growth=3.0, rho_max=1e7, al_every=10, prox0=1e-3, shooting='gn', time_limit=None, seed_orders=None, ref_fill=True, track=False, timing='segment', h_range=(0.25, 2.5),
                verbose=1)


class BatchedALDDP:
  """vmap'ed proximal AL Gauss-Newton DDP over mode orders (fixed arrays: P (N, nP) per order).

  shooting='multiple' (default): multiple-shooting iterate (X, W); the Riccati step solves the LQ with linearised
    dynamics incl. defects; linear update X + a dX, W + a dW (W clipped to bounds); merit
    J + AL(mode rows) + nu * sum |defects|_1 with nu >= 1.5 max |costate| (exact-penalty, SQP-style line search).
  shooting='single': classical DDP forward pass (nonlinear rollout with feedback gains), merit J + AL(mode rows).
  """

  ALPHAS = 0.5 ** np.arange(16)          # parallel backtracking down to 3e-5 (the dynamics have kinks)

  def __init__(self, nlp: MN.ModeNLP, rho0=1e4, rho_max=1e7, al_every=10, prox0=1e-3, shooting='gn', rho_growth=3.0):
    import jax
    import jax.numpy as jp
    self.nlp = nlp
    self.rho0, self.rho_max, self.al_every, self.prox0 = rho0, rho_max, al_every, prox0
    f, s_rows, c_rows = nlp.dynamics, nlp.s_rows, nlp.c_rows
    lc, lT = nlp.stage_cost, nlp.terminal_cost
    nx, nw, N = nlp.nx, nlp.nw, nlp.N
    alphas = jp.asarray(self.ALPHAS)
    wlb, wub = jp.asarray(nlp.w_lb), jp.asarray(nlp.w_ub)
    sqp = shooting == 'sqp'                 # Riccati step with hard linearised dynamics, AL merit (dynamics in the AL)
    multiple = shooting in ('multiple', 'sqp')
    gn = shooting in ('gn', 'sqp')          # dynamics multipliers / penalty in the AL merit

    jf = jax.jacfwd(f, argnums=(0, 1))
    gl = jax.grad(lc, argnums=(0, 1))
    hl = jax.hessian(lc, argnums=(0, 1))
    glT, hlT = jax.grad(lT), jax.hessian(lT)
    js = jax.jacfwd(s_rows, argnums=0)
    jc = jax.jacfwd(c_rows, argnums=0)

    def al_val(eq, ineq, ye, yi, rho):
      return (jp.sum(ye * eq) + 0.5 * rho * jp.sum(eq ** 2)
              + 0.5 / rho * jp.sum(jp.maximum(yi + rho * ineq, 0.0) ** 2 - yi ** 2))

    def merit_of(X, W, P, y, rho, nu):
      J = jp.sum(jax.vmap(lc)(X[:-1], W)) + lT(X[-1])
      se, si = jax.vmap(s_rows)(X[1:], P)
      ce, ci = jax.vmap(c_rows)(W, P)
      m = J + al_val(se, si, y['se'], y['si'], rho) + al_val(ce, ci, y['ce'], y['ci'], rho)
      if multiple:
        m = m + nu * jp.sum(jp.abs(jax.vmap(f)(X[:-1], W) - X[1:]))
      return m

    def viol_of(X, W, P):
      se, si = jax.vmap(s_rows)(X[1:], P)
      ce, ci = jax.vmap(c_rows)(W, P)
      dfx = X[1:] - jax.vmap(f)(X[:-1], W)
      return jp.max(jp.stack([jp.max(jp.abs(se)), jp.max(jp.abs(ce)), jp.max(jp.maximum(si, 0)),
                              jp.max(jp.maximum(ci, 0)), jp.max(jp.abs(dfx))]))

    def al_quad(val, jac, yy, rho, kind):
      if kind == 'eq':
        return jac.T @ (yy + rho * val), rho * jac.T @ jac
      z = yy + rho * val
      a = (z > 0).astype(val.dtype)
      return jac.T @ (a * z), rho * (jac.T * a) @ jac

    def nonlinear_rollout(Xb, Wb, K, kf, alpha):
      def step(x, inp):
        xb, wb, Kk, kk = inp
        w = jp.clip(wb + alpha * kk + Kk @ (x - xb), wlb, wub)     # control-limited by clamping
        xn = f(x, w)
        return xn, (xn, w)
      _, (Xs, Ws) = jax.lax.scan(step, Xb[0], (Xb[:-1], Wb, K, kf))     # X[0] = x_0 always (seed-independent jit)
      return jp.concatenate([Xb[:1], Xs], 0), Ws

    def linear_dir(A, B, d, K, kf):
      def step(dx, inp):
        Ak, Bk, dk, Kk, kk = inp
        dw = kk + Kk @ dx
        dxn = Ak @ dx + Bk @ dw + dk
        return dxn, (dxn, dw)
      _, (dXs, dWs) = jax.lax.scan(step, jp.zeros(nx), (A, B, d, K, kf))
      return jp.concatenate([jp.zeros((1, nx)), dXs], 0), dWs

    def iterate(st, P):
      X, W, y, rho, prox, nu = st['X'], st['W'], st['y'], st['rho'], st['prox'], st['nu']
      A, B = jax.vmap(jf)(X[:-1], W)
      d = jax.vmap(f)(X[:-1], W) - X[1:]
      lx, lw = jax.vmap(gl)(X[:-1], W)
      (lxx, lxw), (lwx, lww) = jax.vmap(hl)(X[:-1], W)
      se, si = jax.vmap(s_rows)(X[1:], P)                               # state rows at x_{k+1}
      Jse, Jsi = jax.vmap(js)(X[1:], P)
      ge, He = jax.vmap(lambda v, j, yy: al_quad(v, j, yy, rho, 'eq'))(se, Jse, y['se'])
      gi, Hi = jax.vmap(lambda v, j, yy: al_quad(v, j, yy, rho, 'in'))(si, Jsi, y['si'])
      gsx, Hsx = ge + gi, He + Hi
      ce, ci = jax.vmap(c_rows)(W, P)
      Jce, Jci = jax.vmap(jc)(W, P)
      ge2, He2 = jax.vmap(lambda v, j, yy: al_quad(v, j, yy, rho, 'eq'))(ce, Jce, y['ce'])
      gi2, Hi2 = jax.vmap(lambda v, j, yy: al_quad(v, j, yy, rho, 'in'))(ci, Jci, y['ci'])
      lw = lw + ge2 + gi2
      lww = lww + He2 + Hi2
      lx = lx.at[1:].add(gsx[:-1])
      lxx = lxx.at[1:].add(Hsx[:-1])
      vN = glT(X[-1]) + gsx[-1]
      VN = hlT(X[-1]) + Hsx[-1]
      eye = jp.eye(nw)
      eyex = jp.eye(nx)

      def back(carry, inp):
        v, V, ok = carry
        Ak, Bk, dk, lxk, lwk, lxxk, lwwk, lwxk = inp
        vd = v + V @ dk
        Qx = lxk + Ak.T @ vd
        Qw = lwk + Bk.T @ vd
        Qxx = lxxk + Ak.T @ V @ Ak
        Qww = lwwk + Bk.T @ V @ Bk + prox * eye                          # proximal / LM term on the stage input
        Qww = 0.5 * (Qww + Qww.T)
        Qwx = lwxk + Bk.T @ V @ Ak
        L = jp.linalg.cholesky(Qww)
        okk = jp.all(jp.isfinite(L))
        L = jp.where(okk, L, eye)
        sol = jax.scipy.linalg.cho_solve((L, True), jp.concatenate([Qwx, Qw[:, None]], 1))
        K, kf = -sol[:, :-1], -sol[:, -1]
        Vn = Qxx + K.T @ Qww @ K + K.T @ Qwx + Qwx.T @ K + (prox * eyex if multiple else 0.0)
        vn = Qx + K.T @ Qww @ kf + K.T @ Qw + Qwx.T @ kf
        return (vn, 0.5 * (Vn + Vn.T), ok & okk), (K, kf, jp.max(jp.abs(vd)))

      (_, _, ok), (K, kf, cost8) = jax.lax.scan(back, (vN, VN, jp.array(True)), (A, B, d, lx, lw, lxx, lww, lwx),
                                                reverse=True)
      K = jp.where(ok, K, 0.0)
      kf = jp.where(ok, kf, 0.0)
      if multiple:
        nu = jp.maximum(nu, 1.5 * jp.max(cost8))
        dX, dW = linear_dir(A, B, d, K, kf)
        Xa = X[None] + alphas[:, None, None] * dX[None]
        Wa = jp.clip(W[None] + alphas[:, None, None] * dW[None], wlb, wub)
      else:
        Xa, Wa = jax.vmap(lambda a: nonlinear_rollout(X, W, K, kf, a))(alphas)
      mfun = (lambda Xc, Wc: merit_gn(Xc, Wc, P, y, rho)) if sqp else (lambda Xc, Wc: merit_of(Xc, Wc, P, y, rho, nu))
      mcur = mfun(X, W)
      mcur = jp.where(st['first'] & (not multiple), jp.inf, mcur)        # single shooting: warm start not dyn.-feasible
      ma = jax.vmap(mfun)(Xa, Wa)
      ma = jp.where(jp.isfinite(ma), ma, jp.inf)
      i = jp.argmin(ma)
      acc = ok & (ma[i] < mcur)
      prox = jp.where(acc, jp.maximum(prox * 0.3, 1e-8), jp.minimum(prox * 10.0, 1e8))
      return dict(st, X=jp.where(acc, Xa[i], X), W=jp.where(acc, Wa[i], W), prox=prox, nu=nu,
                  first=st['first'] & ~acc)

    # ---------------- shooting='gn': proximal AL Gauss-Newton, block-tridiagonal (default) ----------------
    nz = nw + nx                                                         # block k = (w_k, x_{k+1})

    def merit_gn(X, W, P, y, rho):
      J = jp.sum(jax.vmap(lc)(X[:-1], W)) + lT(X[-1])
      se, si = jax.vmap(s_rows)(X[1:], P)
      ce, ci = jax.vmap(c_rows)(W, P)
      dd = jax.vmap(f)(X[:-1], W) - X[1:]
      return (J + al_val(se, si, y['se'], y['si'], rho) + al_val(ce, ci, y['ce'], y['ci'], rho)
              + jp.sum(y['d'] * dd) + 0.5 * rho * jp.sum(dd ** 2))

    def iterate_gn(st, P, debug=False):
      X, W, y, rho, lm = st['X'], st['W'], st['y'], st['rho'], st['prox']
      A, B = jax.vmap(jf)(X[:-1], W)
      dd = jax.vmap(f)(X[:-1], W) - X[1:]
      lx, lw = jax.vmap(gl)(X[:-1], W)
      (lxx, lxw), (lwx, lww) = jax.vmap(hl)(X[:-1], W)
      se, si = jax.vmap(s_rows)(X[1:], P)
      Jse, Jsi = jax.vmap(js)(X[1:], P)
      ge, He = jax.vmap(lambda v, j, yy: al_quad(v, j, yy, rho, 'eq'))(se, Jse, y['se'])
      gi, Hi = jax.vmap(lambda v, j, yy: al_quad(v, j, yy, rho, 'in'))(si, Jsi, y['si'])
      ce, ci = jax.vmap(c_rows)(W, P)
      Jce, Jci = jax.vmap(jc)(W, P)
      ge2, He2 = jax.vmap(lambda v, j, yy: al_quad(v, j, yy, rho, 'eq'))(ce, Jce, y['ce'])
      gi2, Hi2 = jax.vmap(lambda v, j, yy: al_quad(v, j, yy, rho, 'in'))(ci, Jci, y['ci'])
      # gradient / GN Hessian blocks over z_k = (w_k, x_{k+1})
      lam_d = y['d'] + rho * dd                                          # (N, nx)
      gw = lw + ge2 + gi2 + jp.einsum('kij,ki->kj', B, lam_d)
      gx = ge + gi - lam_d                                               # w.r.t. x_{k+1}
      gx = gx.at[:-1].add(lx[1:] + jp.einsum('kij,ki->kj', A[1:], lam_d[1:]))
      gx = gx.at[-1].add(glT(X[-1]))
      g = jp.concatenate([gw, gx], 1)                                    # (N, nz)
      Bm = jp.concatenate([B, -jp.broadcast_to(jp.eye(nx), (N, nx, nx))], 2)   # d r_k / d z_k   (nx, nz)
      D = rho * jp.einsum('kia,kib->kab', Bm, Bm)
      D = D.at[:, :nw, :nw].add(lww + He2 + Hi2)
      D = D.at[:, nw:, nw:].add(He + Hi)
      D = D.at[:-1, nw:, nw:].add(lxx[1:] + rho * jp.einsum('kia,kib->kab', A[1:], A[1:]))
      D = D.at[-1, nw:, nw:].add(hlT(X[-1]))
      # off-diagonal block (k, k-1): d^2 / dz_k dx_k  (x_k lives in z_{k-1}[nw:])
      Lo = jp.zeros((N, nz, nz))
      Lo = Lo.at[1:, :, nw:].set(rho * jp.einsum('kia,kib->kab', Bm[1:], A[1:]))
      Lo = Lo.at[1:, :nw, nw:].add(lwx[1:])
      D = D + lm * jp.eye(nz)[None]
      D = 0.5 * (D + jp.transpose(D, (0, 2, 1)))

      def fwd(carry, inp):                                               # block Cholesky + forward substitution
        Cp, bp, ok = carry
        Dk, Lk, gk = inp
        M = jax.scipy.linalg.solve_triangular(Cp, Lk.T, lower=True).T    # L_k C_{k-1}^{-T}
        S = Dk - M @ M.T
        C = jp.linalg.cholesky(0.5 * (S + S.T))
        okk = jp.all(jp.isfinite(C))
        C = jp.where(okk, C, jp.eye(nz))
        b = jax.scipy.linalg.solve_triangular(C, -gk - M @ bp, lower=True)
        return (C, b, ok & okk), (C, M, b)

      C0 = jp.linalg.cholesky(D[0])
      ok0 = jp.all(jp.isfinite(C0))
      C0 = jp.where(ok0, C0, jp.eye(nz))
      b0 = jax.scipy.linalg.solve_triangular(C0, -g[0], lower=True)
      (_, _, ok), (Cs, Ms, bs) = jax.lax.scan(fwd, (C0, b0, ok0), (D[1:], Lo[1:], g[1:]))
      Cs = jp.concatenate([C0[None], Cs], 0)
      Ms = jp.concatenate([jp.zeros((1, nz, nz)), Ms], 0)
      bs = jp.concatenate([b0[None], bs], 0)

      def bwd(zn, inp):                                                  # C_k^T z_k = b_k - M_{k+1}^T z_{k+1}
        Ck, bk, Mn = inp
        z = jax.scipy.linalg.solve_triangular(Ck.T, bk - Mn.T @ zn, lower=False)
        return z, z

      Mnext = jp.concatenate([Ms[1:], jp.zeros((1, nz, nz))], 0)
      _, dz = jax.lax.scan(bwd, jp.zeros(nz), (Cs, bs, Mnext), reverse=True)
      dz = jp.where(ok, dz, 0.0)
      if debug:
        return g, dz, ok
      dW, dXn = dz[:, :nw], dz[:, nw:]
      Xa = X[None] + alphas[:, None, None] * jp.concatenate([jp.zeros((1, nx)), dXn], 0)[None]
      Wa = jp.clip(W[None] + alphas[:, None, None] * dW[None], wlb, wub)
      mcur = merit_gn(X, W, P, y, rho)
      ma = jax.vmap(lambda Xc, Wc: merit_gn(Xc, Wc, P, y, rho))(Xa, Wa)
      ma = jp.where(jp.isfinite(ma), ma, jp.inf)
      i = jp.argmin(ma)
      acc = ok & (ma[i] < mcur)
      lm = jp.where(acc, jp.where(i == 0, jp.maximum(lm * 0.3, 1e-8), lm), jp.minimum(lm * 10.0, 1e10))
      return dict(st, X=jp.where(acc, Xa[i], X), W=jp.where(acc, Wa[i], W), prox=lm)

    def al_update(st, P):
      X, W, y, rho = st['X'], st['W'], st['y'], st['rho']
      se, si = jax.vmap(s_rows)(X[1:], P)
      ce, ci = jax.vmap(c_rows)(W, P)
      y2 = dict(se=y['se'] + rho * se, si=jp.maximum(y['si'] + rho * si, 0.0),
                ce=y['ce'] + rho * ce, ci=jp.maximum(y['ci'] + rho * ci, 0.0),
                d=y['d'] + rho * (jax.vmap(f)(X[:-1], W) - X[1:]) if gn else y['d'])
      v = viol_of(X, W, P)
      rho2 = jp.where(v > 0.5 * st['vprev'], jp.minimum(rho * rho_growth, self.rho_max), rho)
      return dict(st, y=y2, rho=rho2, vprev=v)

    def init(X, W, P):
      y = dict(se=jp.zeros((N, nlp.n_seq)), si=jp.zeros((N, nlp.n_sin)), ce=jp.zeros((N, nlp.n_ceq)),
               ci=jp.zeros((N, nlp.n_cin)), d=jp.zeros((N, nx)))
      return dict(X=X, W=jp.clip(W, wlb, wub), y=y, rho=jp.asarray(self.rho0), prox=jp.asarray(self.prox0),
                  nu=jp.asarray(1.0), vprev=jp.asarray(jp.inf), first=jp.asarray(True))

    def score(st, P):
      X, W = st['X'], st['W']
      J = jp.sum(jax.vmap(lc)(X[:-1], W)) + lT(X[-1])
      return J, viol_of(X, W, P)

    self._merit_gn = merit_gn
    self._gn_dir = lambda st, P: iterate_gn(st, P, True)
    self._iterate = jax.jit(jax.vmap(iterate_gn if shooting == 'gn' else iterate))
    self._al_update = jax.jit(jax.vmap(al_update))
    self._init = jax.jit(jax.vmap(init))
    self._score = jax.jit(jax.vmap(score))

  def solve_batch(self, orders, iters, pad_to=None, warm=None):
    """Evaluate a list of orders with `iters` iterations each.  Returns (J, v, X, W) numpy arrays."""
    import jax.numpy as jp
    nlp = self.nlp
    n = len(orders)
    m = n if pad_to is None else max(pad_to, n)
    oo = list(orders) + [orders[-1]] * (m - n)          # pad (fixed shape -> one compile)
    P = np.stack([nlp.params(o) for o in oo])
    XW = [nlp.warm_start(o) for o in oo]
    X = np.stack([a for a, _ in XW])
    W = np.stack([b for _, b in XW])
    P, X, W = jp.asarray(P), jp.asarray(X), jp.asarray(W)
    st = self._init(X, W, P)
    for it in range(iters):
      st = self._iterate(st, P)
      if (it + 1) % self.al_every == 0 and it + 1 < iters:
        st = self._al_update(st, P)
    J, v = self._score(st, P)
    J, v = np.asarray(J)[:n], np.asarray(v)[:n]
    J = np.where(np.isfinite(J), J, np.inf)
    v = np.where(np.isfinite(v), v, np.inf)
    return J, v, np.asarray(st['X'])[:n], np.asarray(st['W'])[:n]



class CoMET:
  def __init__(self, task_name, opts):
    self.o = dict(DEFAULTS)
    unknown = set(opts) - set(DEFAULTS)
    assert not unknown, f'unknown opts {unknown}'
    self.o.update(opts)
    self.key = None
    self.task_name = task_name

  def _build(self, task):
    # the jitted evaluator depends on the task class and goal/weights only (x_0 enters through X[0])
    key = (type(task).__name__, np.asarray(task.x_goal).tobytes(), np.asarray(task.Q).tobytes())
    if self.key != key:
      self.space = MN.make_space(task)
      self.nlp = MN.ModeNLP(task, self.space, timing=self.o['timing'], h_range=tuple(self.o['h_range']))
      self.ev = BatchedALDDP(self.nlp, self.o['rho0'], self.o['rho_max'], self.o['al_every'], self.o['prox0'],
                             self.o['shooting'], self.o['rho_growth'])
      self.key = key
    self.nlp.set_task(task)

  def _merit(self, J, v):
    return J + self.o['mu'] * np.maximum(v - self.o['eps_feas'], 0.0)

  def _eval(self, orders, iters, deadline=None):
    """Chunks of `pool` orders (the paper's slot pool refilled from the pending batch)."""
    pool = int(self.o['pool'])
    res = []
    for i in range(0, len(orders), pool):
      if deadline is not None and time.perf_counter() > deadline and res:
        break
      ch = orders[i:i + pool]
      pad = pool if len(orders) > pool else min(pool, 1 << int(np.ceil(np.log2(max(len(ch), 1)))))
      J, v, X, W = self.ev.solve_batch(ch, iters, pad_to=pad)      # few distinct shapes -> few compiles
      res.extend(zip(ch, J, v, X, W))
    return res

  def solve(self, task, seed):
    o = self.o
    t0 = time.perf_counter()
    self._build(task)
    t_build = time.perf_counter() - t0
    deadline = None if o['time_limit'] is None else t0 + float(o['time_limit'])
    V = {}                                             # order -> (J, v)
    traj = {}
    F0 = (self.space.enumerate(int(o['s_seed'])) if o['seed_orders'] is None
          else [tuple(x) for x in o['seed_orders']])
    times = {}
    t1 = time.perf_counter()
    for (od, J, v, X, W) in self._eval(F0, int(o['t_exp']), deadline):
      V[od] = (float(J), float(v))
    times['seed'] = time.perf_counter() - t1
    if o['verbose']:
      self._log('seed', V, times['seed'])
    rounds = 0
    for s in range(int(o['s_max'])):
      if deadline is not None and time.perf_counter() > deadline:
        break
      ranked = sorted(V, key=lambda od: self._merit(*V[od]))
      batch, inb = [], set()
      for od in ranked:
        for nb in self.space.neighborhood(od, int(o['r']), int(o['s_cap'])):
          if nb not in V and nb not in inb:
            batch.append(nb)
            inb.add(nb)
            if len(batch) >= int(o['B']):
              break
        if len(batch) >= int(o['B']):
          break
      if not batch:
        break
      t1 = time.perf_counter()
      for (od, J, v, X, W) in self._eval(batch, int(o['t_exp']), deadline):
        V[od] = (float(J), float(v))
      times[f'round{s + 1}'] = time.perf_counter() - t1
      rounds += 1
      if o['verbose']:
        self._log(f'round{s + 1}', V, times[f'round{s + 1}'])
    # refinement
    feas = [od for od in V if V[od][1] <= o['eps_feas']]
    ref = sorted(feas, key=lambda od: V[od][0])[:int(o['K_ref'])]
    if o['ref_fill'] and len(ref) < int(o['K_ref']):
      # deviation (shrunk CPU budgets): fewer than K_ref feasible orders after t_exp -> fill the refinement set with
      # the best-merit infeasible orders (the paper refines only feasible ones)
      ref += [od for od in sorted(V, key=lambda od: self._merit(*V[od])) if od not in set(ref)][:int(o['K_ref']) - len(ref)]
    if not ref:
      ref = sorted(V, key=lambda od: self._merit(*V[od]))[:int(o['K_ref'])]
    t1 = time.perf_counter()
    R = self._eval(ref, int(o['t_ref']))
    times['refine'] = time.perf_counter() - t1
    rfeas = [r for r in R if r[2] <= o['eps_feas']]
    best = min(rfeas, key=lambda r: r[1]) if rfeas else min(R, key=lambda r: self._merit(r[1], r[2]))
    od, J, v, X, W = best
    us, alt = MN.plan_controls(self.nlp, X, W, self.task_name, seed, bool(o['track']))
    info = dict(best_order=[int(a) for a in od], best_modes=self._names(od), merit=float(self._merit(J, v)),
                J=float(J), violation=float(v), feasible=bool(v <= o['eps_feas']),
                n_orders_evaluated=len(V), n_refined=len(R), n_refined_feasible=len(rfeas),
                n_feasible_explore=len(feas), rounds=rounds, build_s=t_build, times=times,
                total_s=time.perf_counter() - t0,
                plan_goal=float(MN_goal(task, self.nlp.task_states(X)[-1])),
                plan_T=float(X[-1, self.nlp.nx0]), seg_dt=self._seg_dt(od, X),
                budgets={k: o[k] for k in PAPER}, **alt)
    if o['verbose']:
      print('[comet]', {k: v for k, v in info.items() if k != 'budgets'}, flush=True)
    return dict(us=np.asarray(us), info=info)

  def _seg_dt(self, od, X):
    N = self.nlp.N
    b = np.round(np.arange(len(od) + 1) * N / len(od)).astype(int)
    return [float(X[b[s] + 1, self.nlp.nx0 + 1]) for s in range(len(od))]

  def _names(self, od):
    return ['free' if a == 0 else f'face{a}' for a in od]

  def _log(self, tag, V, dt):
    Js = np.array([V[k][0] for k in V])
    vs = np.array([V[k][1] for k in V])
    f = vs <= self.o['eps_feas']
    best = min(V, key=lambda od: self._merit(*V[od]))
    print(f'[comet] {tag}: {len(V)} evaluated, {f.sum()} feasible, best merit {self._merit(*V[best]):.4g} '
          f'order {best} J {V[best][0]:.4g} v {V[best][1]:.2e}  ({dt:.1f}s)', flush=True)


def MN_goal(task, x):
  from mujodico.examples.methods import util
  Q = np.asarray(getattr(task, 'metric_Q', task.Q))
  return util.state_cost(Q, np.asarray(task.x_goal), np.asarray(x), task.quaternion_w_idxs)


def make(task_name, opts):
  return CoMET(task_name, opts)
