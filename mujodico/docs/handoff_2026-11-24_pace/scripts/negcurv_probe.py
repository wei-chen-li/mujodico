"""Stage 5, E5.1 (HANDOFF_closure.md): negative-curvature probe on the single-shooting objective (no cost change).

J_sig(U) = SSQN objective (task cost on the smoothed lifted-law rollout, ssqn.SSQN).  At a plan U, Lanczos
(scipy eigsh, smallest algebraic) on Hessian-vector products (jvp of grad) at sigma 1 and 0.1.  Reports the smallest
eigenvalues, the per-actuator and per-time content of the eigenvector, a line search along +-v (clipped to the box) and
the true metric at the best point.  Pass: a negative eigenvalue whose direction carries grip AND lift content and whose
line search lowers J by > 5%.

usage: python negcurv_probe.py <Task> <seed> <plan.npz|hold> <tag> <out.jsonl> [--sigs 1,0.1] [--k 4]
"""
import os, sys, json, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
from scipy.sparse.linalg import eigsh, LinearOperator
import bench_tasks as T
from ssqn import SSQN


def main():
  name, seed, plan, tag, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
  a = sys.argv
  sigs = [float(v) for v in (a[a.index('--sigs') + 1] if '--sigs' in a else '1,0.1').split(',')]
  k = int(a[a.index('--k') + 1]) if '--k' in a else 4
  t = T.TASKS[name](seed); N, nu = t.horizon, t.nu
  S = SSQN(t)
  U0 = np.zeros((N, nu)) if plan == 'hold' else np.load(plan)['us']
  names = [t.model.actuator(i).name for i in range(nu)]
  lb, ub = (np.asarray(b, float) for b in t.u_bounds)
  r_true0 = S.true_metric(U0)
  for s in sigs:
    eps = jp.asarray(S.base * s)
    # J and its HVP via the jitted value_and_grad (forward-over-reverse on the gradient)
    J0, G0 = S.vg(jp.asarray(U0.ravel()), eps); J0 = float(J0)
    hvp = jax.jit(lambda u, v: jax.jvp(lambda z: S.vg(z, eps)[1], (u,), (v,))[1])
    u0 = jp.asarray(U0.ravel()); nh = [0]
    def mv(v):
      nh[0] += 1
      return np.asarray(hvp(u0, jp.asarray(np.asarray(v, float).ravel())))
    tic = time.time()
    L = LinearOperator((N * nu, N * nu), matvec=mv, dtype=np.float64)
    w, V = eigsh(L, k=k, which='SA', tol=1e-4, maxiter=3000)
    order = np.argsort(w); w = w[order]; V = V[:, order]
    tl = time.time() - tic
    res = []
    for i in range(k):
      v = V[:, i].reshape(N, nu)
      act = {n_: round(float(np.sum(v[:, j] ** 2)), 3) for j, n_ in enumerate(names)}
      tt = np.sum(v ** 2, 1); kpk = int(np.argmax(tt)); tspan = [int(np.argmax(np.cumsum(tt) > 0.1)), int(np.argmax(np.cumsum(tt) > 0.9))]
      # line search along +-v (step in units of the vector norm 1), clipped to the box
      best = (J0, 0.0)
      for sgn in (1, -1):
        for al in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
          Ut = np.clip(U0 + sgn * al * v, lb, ub)
          Jt = float(S.vg(jp.asarray(Ut.ravel()), eps)[0])
          if Jt < best[0]:
            best = (Jt, sgn * al)
      Ub = np.clip(U0 + best[1] * v, lb, ub)
      r_true = S.true_metric(Ub) if best[1] != 0 else r_true0
      gproj = float(np.dot(np.asarray(G0), V[:, i]))
      res.append(dict(eig=float(w[i]), act=act, t_peak=kpk, t_span=tspan, grad_proj=round(gproj, 5), ls_best_step=best[1],
                      ls_rel_drop=round((J0 - best[0]) / max(abs(J0), 1e-12), 4), true_at_best=round(r_true, 4)))
    row = dict(task=name, seed=seed, tag=tag, sig=s, J0=J0, gnorm=float(np.linalg.norm(np.asarray(G0))), true0=r_true0,
               hvps=nh[0], t_lanczos=round(tl, 1), modes=res)
    print(json.dumps(row), flush=True)
    with open(out, 'a') as fh:
      fh.write(json.dumps(row) + '\n')


if __name__ == '__main__':
  main()
