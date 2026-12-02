"""CMA-ES baseline: derivative-free shooting on the honest true law.

Optimizer: pycma (N. Hansen's reference implementation, `cma` 4.6.0), BIPOP-free default CMA-ES with optional IPOP
restarts.  Decision variables: controls at K knots per actuator, linearly interpolated over the horizon (K = horizon
gives one variable per step), normalised to [0, 1] over the actuator range (cma's box handling; unbounded actuators get
+-1).  Objective: the task's own cost  sum_k (x_k - x_g)'Q(x_k - x_g) + (u_k - u_ref)'R(u_k - u_ref) + l_T(x_N)
(quaternion-aware, the cost every planner in this repo optimises) of the rollout under the SAME law as the judge
(TGATE true law + consistent SAP step, contact smoothing 0).  Each generation is one vmapped batch of rollouts.

opts: knots (10), sigma0 (0.3, in normalised units), popsize (cma default 4 + 3 ln n), maxfevals (200000),
      time_limit_s (900), restarts (9; IPOP doubling), cma_seed (0), init ('zero' = task.us_init).
The returned plan is the best evaluated sample (cma's xbest).
"""
import time

import numpy as np


class _CMAES:
  def __init__(self, task_name, opts):
    o = dict(knots=10, sigma0=0.3, popsize=None, maxfevals=200000, time_limit_s=900.0, restarts=9, cma_seed=0)
    o.update(opts)
    self.o = o
    self._key = None

  def _build(self, task):
    import jax
    import jax.numpy as jp
    import bl_common as C
    from mujodico.examples.methods import util
    sim = C._simulator(task)
    step = sim.transcription.true_step
    qi = task.quaternion_w_idxs

    def cost(x0, us, Q, Qf, R, g, ur):
      def f(x, u):
        xn = step(x, u, jp.asarray(0.0))[0]
        return xn, xn
      _, xs = jax.lax.scan(f, x0, us)
      X = jp.concatenate([x0[None], xs])
      sc = jax.vmap(lambda x: util.state_cost(Q, g, x, qi))(X[:-1])
      cc = jax.vmap(lambda u: util.control_cost(R, ur, u))(us)
      J = jp.sum(sc) + jp.sum(cc) + util.state_cost(Qf, g, X[-1], qi)
      return jp.where(jp.isfinite(J), J, 1e12)

    self._batch = jax.jit(jax.vmap(cost, in_axes=(None, 0, None, None, None, None, None)))

  def solve(self, task, seed):
    import cma
    import jax.numpy as jp
    key = (type(task).__name__, task.horizon)
    if self._key != key:
      self._build(task)
      self._key = key
    o = self.o
    N, nu = task.horizon, task.nu
    K = int(min(o['knots'], N))
    lb, ub = (np.asarray(b, float) for b in task.u_bounds)
    lb = np.where(np.isfinite(lb), lb, -1.0)
    ub = np.where(np.isfinite(ub), ub, 1.0)
    tk = np.linspace(0, N - 1, K)
    W = np.stack([np.interp(np.arange(N), tk, np.eye(K)[i]) for i in range(K)], 1)   # (N, K) interpolation

    def decode(z):           # z (..., K*nu) in [0, 1]
      v = lb + (ub - lb) * np.asarray(z).reshape(*np.shape(z)[:-1], K, nu)
      return np.einsum('nk,...ku->...nu', W, v)

    u0 = np.asarray(task.us_init, float)
    z0 = ((u0[np.round(tk).astype(int)] - lb) / (ub - lb)).reshape(-1)
    args = tuple(jp.asarray(np.asarray(a, float)) for a in (task.x_0, task.Q, task.Qf, task.R, task.x_goal, task.u_ref))
    x0, Q, Qf, R, g, ur = args

    def f_batch(Z):
      us = decode(np.asarray(Z))
      return np.asarray(self._batch(x0, jp.asarray(us), Q, Qf, R, g, ur))

    t0 = time.perf_counter()
    best = (np.inf, z0)
    nfev, gens, run = 0, 0, 0
    pop = o['popsize']
    hist = []
    while True:
      copts = dict(bounds=[0.0, 1.0], seed=int(o['cma_seed']) + 1000 * run + 1, verbose=-9,
                   maxfevals=max(1, int(o['maxfevals']) - nfev))
      if pop:
        copts['popsize'] = int(pop)
      es = cma.CMAEvolutionStrategy(np.clip(z0, 0, 1), float(o['sigma0']), copts)
      while not es.stop() and time.perf_counter() - t0 < float(o['time_limit_s']):
        Z = es.ask()
        fz = f_batch(np.stack(Z))
        es.tell(Z, fz.tolist())
        nfev += len(Z)
        gens += 1
        i = int(np.argmin(fz))
        if fz[i] < best[0]:
          best = (float(fz[i]), np.asarray(Z[i]))
        if gens % 20 == 0:
          hist.append((round(time.perf_counter() - t0, 1), nfev, best[0]))
      run += 1
      if (run > int(o['restarts']) or nfev >= int(o['maxfevals'])
          or time.perf_counter() - t0 >= float(o['time_limit_s'])):
        break
      pop = 2 * (pop or es.popsize)   # IPOP
    us = decode(best[1])
    return dict(us=us, info=dict(best_cost=best[0], nfev=nfev, generations=gens, runs=run, n_var=K * nu,
                                 popsize=int(es.popsize), stop={k: str(v) for k, v in es.stop().items()},
                                 time_s=time.perf_counter() - t0, hist=hist[-10:]))


def make(task_name, opts):
  return _CMAES(task_name, opts)
