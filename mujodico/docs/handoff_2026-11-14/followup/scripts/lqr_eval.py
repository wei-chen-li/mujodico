"""TVLQR tracking of a plan, linearized through the planning law at smoothing
eps_lin, simulated under the true law (smoothing 0, no far-field cap)."""
import numpy as np, jax, jax.numpy as jp
_cache = {}

def _fns(plan, true, nu, ulb, uub):
    key = (id(plan), id(true))
    if key in _cache: return _cache[key]
    def step_fn(m):
        tr = m.transcription
        def g(x, u, eps):
            cf = -tr.stage_equality(x, jp.concatenate([u, jp.zeros(tr.nw - nu)]), None, eps)
            return tr.dynamics(x, jp.concatenate([u, cf]))
        return g
    g_plan, g_true = step_fn(plan), step_fn(true)
    jac = jax.jit(jax.vmap(jax.jacfwd(g_plan, argnums=(0, 1)), in_axes=(0, 0, None)))
    @jax.jit
    def closed_loop(xs, us, K):
        def body(x, k):
            u = jp.clip(us[k] + K[k] @ (x - xs[k]), ulb, uub)
            xn = g_true(x, u, 0.0)
            return xn, xn
        _, X = jax.lax.scan(body, xs[0], jp.arange(us.shape[0]))
        return jp.concatenate([xs[:1], X])
    _cache[key] = (jac, closed_loop)
    return _cache[key]

def tvlqr_true(plan, true, task, xs, us, eps_lin):
    nu, nq = task.nu, task.model.nq
    ulb, uub = (np.asarray(b) for b in task.u_bounds)
    jac, closed_loop = _fns(plan, true, nu, ulb, uub)
    A, B = (np.asarray(a) for a in jac(jp.asarray(xs[:-1]), jp.asarray(us), eps_lin))
    n = xs.shape[1]
    Qd = np.diag(np.r_[np.ones(nq), 0.1 * np.ones(n - nq)]); R = 1e-2 * np.eye(nu)
    P = 10 * Qd; K = np.zeros((len(us), nu, n))
    for k in range(len(us) - 1, -1, -1):
        S = R + B[k].T @ P @ B[k]
        K[k] = -np.linalg.solve(S, B[k].T @ P @ A[k])
        P = Qd + A[k].T @ P @ (A[k] + B[k] @ K[k]); P = 0.5 * (P + P.T)
    return np.asarray(closed_loop(jp.asarray(xs), jp.asarray(us), jp.asarray(K)))
