"""MCTS+IPOPT: the mode-search baseline of CoMET (Li & Chalvatzaki, arXiv 2609.21803, Sec. IV-A), reimplemented.

Paper: "UCT with c = 0.8 (hyperparameter sweep), virtual loss, random rollouts; reward J_best / J_hat for a feasible
order, zero otherwise; each order evaluated by IPOPT via CasADi (MUMPS, exact Hessians); 16 single-threaded processes;
120 s cap."  Unspecified in the paper (our choice, see NOTES): expansion policy, rollout depth/stop rule, IPOPT
tolerances / iteration limit.

Tree: a node is an order prefix (root = (free,), all admissible orders start in free motion).  Actions = admissible
next modes, plus STOP (evaluate the prefix itself as the order).  Selection: UCT on mean reward + c sqrt(ln N_parent /
N_child); unvisited actions first (expansion of one untried action per iteration, in random order).  Rollout from the
new node: append uniformly random admissible actions (STOP included) until STOP or the segment cap.  The resulting
complete order is evaluated by the mode-fixed NLP (mode_nlp.ModeNLP, same model/rows/warm start as CoMET) with IPOPT
(exact Hessian of the Lagrangian, MUMPS); orders already evaluated are looked up (no new NLP).  Reward = J_best / J
if v <= eps_feas else 0, where J_best is the best feasible J so far (so rewards are re-normalised as J_best improves;
we store raw (J, v) per evaluation and recompute the reward on backup).  Parallelism: `workers` processes, each with
its own IPOPT + JAX instance; in-flight paths carry a virtual loss (counted as a visit with reward 0) until their
result is backed up.  Returns the best feasible order's IPOPT trajectory (lowest J; lowest merit if none feasible).

opts (paper value in brackets): c (0.8), time_limit (120 s, wall, search only; build/compile reported separately),
  workers (16; default 4 here: shared login node), s_cap (8), eps_feas (1e-3), mu (100), ipopt_max_iter (3000),
  ipopt_tol (1e-6), ipopt_max_wall (60 s per NLP), seed (0), max_evals (None).
"""
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(_HERE) not in sys.path:
  sys.path.insert(0, os.path.dirname(_HERE))
from methods import mode_nlp as MN  # noqa: E402

PAPER = dict(c=0.8, time_limit=120.0, workers=16, s_cap=8, eps_feas=1e-3, mu=100.0)
DEFAULTS = dict(PAPER, workers=4, ipopt_max_iter=3000, ipopt_tol=1e-6, ipopt_max_wall=30.0, hessian='exact',
                timing='segment', h_range=(0.25, 2.5), track=False, seed=0, max_evals=None,
                ipopt_print=0, verbose=1)


# ----------------------------------------------------------------------------------------------------------------------
# mode-fixed NLP for IPOPT
# ----------------------------------------------------------------------------------------------------------------------
class IpoptModeNLP:
  """Direct transcription of the mode-fixed NLP (mode_nlp.ModeNLP rows) for IPOPT.

  z = [w_0, x_1, w_1, x_2, ..., w_{N-1}, x_N];  constraints: x_{k+1} - f(x_k, w_k) = 0, the ENABLED state rows of
  stage k at x_{k+1} (gap = 0 on the active face's geom row; gap >= 0 on the others; 3 face-region rows); masked rows
  are dropped (IPOPT needs no zero rows).  Control rows become variable bounds: u in u_bounds, lambda_c in [0, inf) if
  row c is active, [0, 0] otherwise; state bounds as variable bounds.  Exact Hessian of the Lagrangian:
  block-diagonal in (x_k, w_k) per stage (+ x_N), from jax.hessian of the stage Lagrangian.
  """

  def __init__(self, nlp: MN.ModeNLP):
    import jax
    import jax.numpy as jp
    self.nlp = nlp
    nx, nw, N = nlp.nx, nlp.nw, nlp.N
    self.nb = nb = nw + nx
    self.n = N * nb
    f, s_rows, lc, lT = nlp.dynamics, nlp.s_rows, nlp.stage_cost, nlp.terminal_cost
    nse, nsi = nlp.n_seq, nlp.n_sin
    self.nsi_core = nlp.nc + 6                                         # gap + region rows (x bounds -> var bounds)

    def unpack(z, x0):
      Z = z.reshape(N, nb)
      W, Xn = Z[:, :nw], Z[:, nw:]
      X = jp.concatenate([x0[None], Xn], 0)
      return X, W

    def obj(z, x0):
      X, W = unpack(z, x0)
      return jp.sum(jax.vmap(lc)(X[:-1], W)) + lT(X[-1])

    def cons_full(z, x0, P):
      X, W = unpack(z, x0)
      dyn = X[1:] - jax.vmap(f)(X[:-1], W)
      se, si = jax.vmap(s_rows)(X[1:], P)
      return dyn, se, si[:, :self.nsi_core]

    jfx = jax.jacfwd(f, argnums=(0, 1))
    js = jax.jacfwd(lambda x, p: tuple(a for a in s_rows(x, p)), argnums=0)

    def jac_full(z, x0, P):
      X, W = unpack(z, x0)
      A, B = jax.vmap(jfx)(X[:-1], W)
      Jse, Jsi = jax.vmap(js)(X[1:], P)
      return A, B, Jse, Jsi[:, :self.nsi_core]

    def stage_lag(x, w, sigma, yd, yse, ysi, Pprev):
      se, si = s_rows(x, Pprev)
      return sigma * lc(x, w) - yd @ f(x, w) + yse @ se + ysi @ si[:self.nsi_core]

    def term_lag(x, sigma, yse, ysi, Pprev):
      se, si = s_rows(x, Pprev)
      return sigma * lT(x) + yse @ se + ysi @ si[:self.nsi_core]

    hs = jax.hessian(lambda v, *a: stage_lag(v[:nx], v[nx:], *a))
    hT = jax.hessian(term_lag)

    def hess_full(z, x0, P, sigma, Yd, Yse, Ysi):
      X, W = unpack(z, x0)
      V = jp.concatenate([X[:-1], W], 1)                                 # (N, nx + nw) stage variables (x_k, w_k)
      Pprev = jp.concatenate([P[:1], P[:-1]], 0)
      Yse0 = jp.concatenate([jp.zeros((1, nse)), Yse[:-1]], 0)           # rows of x_k come from stage k-1
      Ysi0 = jp.concatenate([jp.zeros((1, self.nsi_core)), Ysi[:-1]], 0)
      Hs = jax.vmap(lambda v, yd, a, b, p: hs(v, sigma, yd, a, b, p))(V, Yd, Yse0, Ysi0, Pprev)
      HT = hT(X[-1], sigma, Yse[-1], Ysi[-1], P[-1])
      return Hs, HT

    self._obj = jax.jit(obj)
    self._grad = jax.jit(jax.grad(obj))
    self._cons = jax.jit(cons_full)
    self._jac = jax.jit(jac_full)
    self._hess = jax.jit(hess_full)
    self._build_patterns()

  def _build_patterns(self):
    nlp = self.nlp
    nx, nw, N, nb = nlp.nx, nlp.nw, nlp.N, self.nb
    xcol = lambda k: (k - 1) * nb + nw + np.arange(nx)                   # columns of x_k (k >= 1)
    wcol = lambda k: k * nb + np.arange(nw)
    # dynamics jacobian pattern (rows k*nx .. ): -A (x_k), -B (w_k), I (x_{k+1})
    r, c = [], []
    for k in range(N):
      rows = k * nx + np.arange(nx)
      if k >= 1:
        rr, cc = np.meshgrid(rows, xcol(k), indexing='ij')
        r.append(rr.ravel()); c.append(cc.ravel())
      rr, cc = np.meshgrid(rows, wcol(k), indexing='ij')
      r.append(rr.ravel()); c.append(cc.ravel())
      r.append(rows); c.append(xcol(k + 1))
    self.dyn_r, self.dyn_c = np.concatenate(r), np.concatenate(c)
    # Hessian (lower triangle): per-stage dense block over (x_k, w_k) (stage 0: w_0 only), terminal x_N block
    hr, hc, src = [], [], []                                             # src = (kind, k, i, j)
    for k in range(N):
      g = np.concatenate([xcol(k) if k >= 1 else np.full(nx, -1), wcol(k)])
      for i in range(nx + nw):
        for j in range(nx + nw):
          if g[i] < 0 or g[j] < 0 or g[i] < g[j]:
            continue
          hr.append(g[i]); hc.append(g[j]); src.append((0, k, i, j))
    g = xcol(N)
    for i in range(nx):
      for j in range(nx):
        if g[i] >= g[j]:
          hr.append(g[i]); hc.append(g[j]); src.append((1, 0, i, j))
    self.h_r, self.h_c = np.array(hr), np.array(hc)
    src = np.array(src)
    self.h_stage = src[:, 0] == 0
    self.h_k, self.h_i, self.h_j = src[:, 1], src[:, 2], src[:, 3]

  def solve(self, order, x0, Xws, Wws, opts):
    from methods import ipopt_c
    import jax.numpy as jp
    nlp = self.nlp
    nx, nw, nu, nc, N, nb = nlp.nx, nlp.nw, nlp.nu, nlp.nc, nlp.N, self.nb
    P = nlp.params(order)
    oh, act = P[:, :nc], P[:, nc]
    # enabled rows per stage
    last = P[:, nc + 17]
    se_sel = [np.concatenate([np.where(oh[k] > 0.5)[0], [nc] if last[k] > 0.5 else []]).astype(int)
              for k in range(N)]                                         # active gap rows + terminal time row
    act2 = P[:, nc + 8]
    si_sel = [np.concatenate([np.where(oh[k] < 0.5)[0], nc + np.arange(3)[np.full(3, act[k] > 0.5)],
                              nc + 3 + np.arange(3)[np.full(3, act2[k] > 0.5)]]) for k in range(N)]
    ke = np.concatenate([np.full(len(s), k) for k, s in enumerate(se_sel)]).astype(int)
    ie = np.concatenate(se_sel).astype(int)
    ki = np.concatenate([np.full(len(s), k) for k, s in enumerate(si_sel)]).astype(int)
    ii = np.concatenate(si_sel).astype(int)
    ne, ni = len(ke), len(ki)
    m = N * nx + ne + ni
    gl = np.concatenate([np.zeros(N * nx), np.zeros(ne), np.full(ni, -1e20)])
    gu = np.zeros(m)
    # variable bounds
    xl = np.full((N, nb), -1e20)
    xu = np.full((N, nb), 1e20)
    xl[:, :nu], xu[:, :nu] = nlp.u_lb, nlp.u_ub
    xl[:, nu:nu + nc] = 0.0
    xu[:, nu:nu + nc] = np.where(oh > 0.5, 1e20, 0.0)
    seg_start = P[:, nc + 16] > 0.5                                      # delta (time-step change) only there
    xl[:, nw - 1] = np.where(seg_start, -1e20, 0.0)
    xu[:, nw - 1] = np.where(seg_start, 1e20, 0.0)
    xl[:, nw + nlp.xb_idx] = nlp.x_lb
    xu[:, nw + nlp.xb_idx] = nlp.x_ub
    # jacobian pattern: dynamics + enabled state rows (dense in x_{k+1})
    xcol = lambda k: (k - 1) * nb + nw + np.arange(nx)
    rows_e = N * nx + np.arange(ne)
    rows_i = N * nx + ne + np.arange(ni)
    re_r = np.repeat(rows_e, nx); re_c = np.concatenate([xcol(k + 1) for k in ke]) if ne else np.zeros(0, int)
    ri_r = np.repeat(rows_i, nx); ri_c = np.concatenate([xcol(k + 1) for k in ki]) if ni else np.zeros(0, int)
    jr = np.concatenate([self.dyn_r, re_r, ri_r])
    jcn = np.concatenate([self.dyn_c, re_c, ri_c])
    Pj, x0j = jp.asarray(P), jp.asarray(x0)
    eyex = np.eye(nx)
    hs, hk, hi, hj = self.h_stage, self.h_k, self.h_i, self.h_j

    def f(z):
      return float(self._obj(jp.asarray(z), x0j))

    def grad(z):
      return np.asarray(self._grad(jp.asarray(z), x0j))

    def g(z):
      dyn, se, si = self._cons(jp.asarray(z), x0j, Pj)
      se, si = np.asarray(se), np.asarray(si)
      return np.concatenate([np.asarray(dyn).ravel(), se[ke, ie], si[ki, ii]])

    def jac(z):
      A, B, Jse, Jsi = (np.asarray(a) for a in self._jac(jp.asarray(z), x0j, Pj))
      vals = []
      for k in range(N):
        if k >= 1:
          vals.append(-A[k].ravel())
        vals.append(-B[k].ravel())
        vals.append(np.ones(nx))
      return np.concatenate(vals + [Jse[ke, ie].ravel(), Jsi[ki, ii].ravel()])

    def hess(z, sigma, lam):
      Yd = lam[:N * nx].reshape(N, nx)
      Yse = np.zeros((N, nlp.n_seq)); Yse[ke, ie] = lam[N * nx:N * nx + ne]
      Ysi = np.zeros((N, self.nsi_core)); Ysi[ki, ii] = lam[N * nx + ne:]
      Hs, HT = self._hess(jp.asarray(z), x0j, Pj, sigma, jp.asarray(Yd), jp.asarray(Yse), jp.asarray(Ysi))
      Hs, HT = np.asarray(Hs), np.asarray(HT)
      out = np.empty(len(hs))
      out[hs] = Hs[hk[hs], hi[hs], hj[hs]]
      out[~hs] = HT[hi[~hs], hj[~hs]]
      return out
    if opts.get('hessian', 'exact') != 'exact':
      hess = None

    prof = {}

    def timed(name, fn):
      def w(*a):
        t1 = time.perf_counter()
        out = fn(*a)
        c, tt = prof.get(name, (0, 0.0))
        prof[name] = (c + 1, tt + time.perf_counter() - t1)
        return out
      return w
    f, grad, g, jac, hess = (timed(n, fn) for n, fn in (('f', f), ('grad', grad), ('g', g), ('jac', jac),
                                                         ('hess', hess)))
    z0 = np.concatenate([Wws, Xws[1:]], 1).ravel()
    z0 = np.clip(z0, xl.ravel(), xu.ravel())
    o = {'print_level': int(opts.get('ipopt_print', 0)), 'linear_solver': 'mumps',
         'hessian_approximation': 'exact' if hess is not None else 'limited-memory', 'max_iter': int(opts['ipopt_max_iter']), 'tol': float(opts['ipopt_tol']),
         'max_wall_time': float(opts['ipopt_max_wall']), 'sb': 'yes'}
    t0 = time.perf_counter()
    hr_, hc_ = (self.h_r, self.h_c) if hess is not None else (np.zeros(0, int), np.zeros(0, int))
    r = ipopt_c.solve(self.n, xl.ravel(), xu.ravel(), m, gl, gu, jr, jcn, hr_, hc_, f, grad, g, jac,
                      hess if hess is not None else (lambda *a: np.zeros(0)), z0, o)
    Z = r['x'].reshape(N, nb)
    W, X = Z[:, :nw], np.concatenate([x0[None], Z[:, nw:]], 0)
    J, v = nlp.score(X, W, order)
    return dict(J=J, v=v, X=X, W=W, status=r['status_msg'], time=time.perf_counter() - t0, errors=r['errors'],
                prof={k: (c, round(tt, 3)) for k, (c, tt) in prof.items()})


# ----------------------------------------------------------------------------------------------------------------------
# worker processes
# ----------------------------------------------------------------------------------------------------------------------
_W = {}


def _worker_init(task_name, seed, opts):
  _W['opts'] = opts
  os.environ.setdefault('JAX_PLATFORMS', 'cpu')
  os.environ.setdefault('OMP_NUM_THREADS', '1')
  import bl_common as C
  task = C.make_task(task_name, seed)
  space = MN.make_space(task)
  nlp = MN.ModeNLP(task, space, timing=_W['opts']['timing'], h_range=tuple(_W['opts']['h_range']))
  _W['task'], _W['nlp'], _W['ip'] = task, nlp, IpoptModeNLP(nlp)


def _worker_eval(order, opts):
  nlp, ip = _W['nlp'], _W['ip']
  X, W = nlp.warm_start(order)
  try:
    r = ip.solve(order, nlp.x0, X, W, opts)
  except Exception as e:  # noqa
    return dict(order=order, J=np.inf, v=np.inf, X=None, W=None, status='error: ' + repr(e)[:200], time=0.0)
  r['order'] = order
  return r


def _worker_warmup(opts):
  t0 = time.perf_counter()
  _worker_eval((0,), dict(opts, ipopt_max_iter=2))
  return time.perf_counter() - t0


# ----------------------------------------------------------------------------------------------------------------------
# MCTS
# ----------------------------------------------------------------------------------------------------------------------
def _to_task_controls(X, W, nx0, nu, N, dt, ub):
  """Same resampling as mode_nlp.ModeNLP.to_task_controls (variable time grid -> fixed dt grid)."""
  tau = np.maximum.accumulate(np.clip(np.asarray(X)[:, nx0], 0.0, None))
  tau[-1] = max(tau[-1], N * dt)
  U = np.asarray(W)[:, :nu]
  out = np.zeros((N, nu))
  for j in range(N):
    ov = np.clip(np.minimum(tau[1:], (j + 1) * dt) - np.maximum(tau[:-1], j * dt), 0.0, None)
    out[j] = (ov[:, None] * U).sum(0) / ov.sum() if ov.sum() > 0 else U[-1]
  return np.clip(out, ub[0], ub[1])


class _Node:
  __slots__ = ('prefix', 'children', 'untried', 'n', 'w', 'vl')

  def __init__(self, prefix, actions):
    self.prefix, self.children, self.untried = prefix, {}, list(actions)
    self.n, self.w, self.vl = 0, 0.0, 0


STOP = -1


class MCTSIpopt:
  def __init__(self, task_name, opts):
    self.o = dict(DEFAULTS)
    unknown = set(opts) - set(DEFAULTS)
    assert not unknown, f'unknown opts {unknown}'
    self.o.update(opts)
    self.task_name = task_name

  def _actions(self, prefix):
    acts = [b for b in range(self.space.n_modes) if self.space.transition_ok(prefix[-1], b)] \
        if len(prefix) < self.o['s_cap'] else []
    return [STOP] + acts

  def _reward(self, J, v):
    if v > self.o['eps_feas'] or not np.isfinite(J) or self.J_best is None:
      return 0.0
    return float(self.J_best / J)

  def solve(self, task, seed):
    from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
    import multiprocessing as mp
    o = self.o
    rng = np.random.default_rng(int(o['seed']))
    self.space = MN.make_space(task)
    t0 = time.perf_counter()
    ex = ProcessPoolExecutor(int(o['workers']), mp_context=mp.get_context('spawn'), initializer=_worker_init,
                             initargs=(self.task_name, seed, o))
    try:
      warm = [ex.submit(_worker_warmup, o) for _ in range(int(o['workers']))]
      t_compile = max(w.result() for w in warm)
      t_build = time.perf_counter() - t0
      root = _Node((0,), self._actions((0,)))
      rng.shuffle(root.untried)
      evals = {}                                                         # order -> result dict (J, v, X, W, ...)
      paths_waiting = {}                                                 # order -> list of node paths
      pending = {}                                                       # future -> order
      self.J_best = None
      n_sel, n_iter = 0, 0
      ipopt_times = []
      t_start = time.perf_counter()
      deadline = t_start + float(o['time_limit'])
      max_evals = o['max_evals']

      def backup(path, r):
        for nd in path:
          nd.vl -= 1
          nd.n += 1
          nd.w += r

      def select():
        node, path = root, [root]
        root.vl += 1
        while True:
          if node.untried:
            a = node.untried.pop()
            if a == STOP:
              order = node.prefix
              child = node.children.setdefault(STOP, _Node(node.prefix, []))
            else:
              p = node.prefix + (a,)
              child = _Node(p, self._actions(p))
              rng.shuffle(child.untried)
              node.children[a] = child
              # random rollout from the new child
              order = p
              while True:
                acts = self._actions(order)
                b = acts[rng.integers(len(acts))]
                if b == STOP:
                  break
                order = order + (b,)
            child.vl += 1
            path.append(child)
            return order, path
          if not node.children:
            return node.prefix, path
          ln = np.log(max(node.n + node.vl, 1))
          best, ba = -np.inf, None
          for a, ch in node.children.items():
            nn = ch.n + ch.vl                                            # virtual loss: in-flight visits count, reward 0
            u = ch.w / max(nn, 1) + o['c'] * np.sqrt(ln / max(nn, 1))
            if u > best:
              best, ba = u, a
          node = node.children[ba]
          node.vl += 1
          path.append(node)
          if ba == STOP:
            return node.prefix, path

      while True:
        now = time.perf_counter()
        stop = now >= deadline or (max_evals is not None and len(evals) + len(pending) >= max_evals)
        while not stop and len(pending) < int(o['workers']):
          order, path = select()
          n_iter += 1
          if order in evals:
            r = evals[order]
            backup(path, self._reward(r['J'], r['v']))
            if n_iter > 50 * (len(evals) + 10):                          # tree exhausted
              stop = True
            continue
          if order in paths_waiting:
            paths_waiting[order].append(path)
            continue
          paths_waiting[order] = [path]
          pending[ex.submit(_worker_eval, order, o)] = order
          n_sel += 1
        if not pending:
          break
        done, _ = wait(list(pending), timeout=max(0.05, deadline - time.perf_counter()), return_when=FIRST_COMPLETED)
        if not done and time.perf_counter() >= deadline:
          break
        for fu in done:
          order = pending.pop(fu)
          r = fu.result()
          evals[order] = r
          ipopt_times.append(r['time'])
          if r['v'] <= o['eps_feas'] and np.isfinite(r['J']) and (self.J_best is None or r['J'] < self.J_best):
            self.J_best = r['J']
          for path in paths_waiting.pop(order):
            backup(path, self._reward(r['J'], r['v']))
          if o['verbose'] > 1:
            print(f"[mcts] {order} J {r['J']:.4g} v {r['v']:.2e} {r['status']} {r['time']:.1f}s", flush=True)
      t_search = time.perf_counter() - t_start
      for fu in pending:
        fu.cancel()
    finally:
      ex.shutdown(wait=False, cancel_futures=True)
    res = [r for r in evals.values() if r['X'] is not None]
    feas = [r for r in res if r['v'] <= o['eps_feas']]
    merit = lambda r: MN.merit(r['J'], r['v'], o['mu'], o['eps_feas'])
    best = min(feas, key=lambda r: r['J']) if feas else min(res, key=merit)
    from methods.comet import MN_goal
    nx0, N, dt = task.nx, task.horizon, float(task.model.opt.timestep)
    nu = task.nu
    info = dict(best_order=[int(a) for a in best['order']],
                best_modes=['free' if a == 0 else f'face{a}' for a in best['order']],
                merit=float(merit(best)), J=float(best['J']), violation=float(best['v']), feasible=bool(feas),
                ipopt_status=best['status'], n_orders_evaluated=len(evals), n_feasible=len(feas),
                n_selections=n_iter, build_s=t_build, compile_s=t_compile, search_s=t_search,
                ipopt_time_median=float(np.median(ipopt_times)) if ipopt_times else None,
                status_counts={s: sum(1 for r in evals.values() if r['status'] == s)
                               for s in set(r['status'] for r in evals.values())},
                plan_goal=float(MN_goal(task, best['X'][-1][:nx0])), plan_T=float(best['X'][-1, nx0]),
                budgets={k: o[k] for k in PAPER})
    if o['verbose']:
      print('[mcts]', {k: v for k, v in info.items() if k != 'budgets'}, flush=True)
    nlp = MN.ModeNLP(task, self.space, timing=o['timing'], h_range=tuple(o['h_range']))
    us, alt = MN.plan_controls(nlp, best['X'], best['W'], self.task_name, seed, bool(o['track']))
    info.update(alt)
    return dict(us=us, info=info)


def make(task_name, opts):
  return MCTSIpopt(task_name, opts)
