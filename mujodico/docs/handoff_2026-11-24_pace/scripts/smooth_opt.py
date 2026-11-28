"""Optimization test of configuration-space (correlated) contact smoothing (2026-11-24, PACE session).

Single-shooting L-BFGS-B over the controls on the averaged model of smooth_probe.py (objects' next state = mean over K
copies with the robot displaced by a shared delta ~ N(0, rho^2 diag)), cost untouched, from all-zero controls
(hold the start), with a rho ladder (default 0.10 -> 0.05 -> 0.02 -> 0).  Every level is judged by the TRUE law (CPU);
the controls of every level are saved (for PLF-V --from-us hand-offs).

usage: python smooth_opt.py <Task> <seed> <outdir> [--K 512] [--rhos 0.1,0.05,0.02,0] [--sig 1] [--iters 100]
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, jax, jax.numpy as jp
from scipy.optimize import minimize
import smooth_probe as P
from ilqr import opt


def main():
  name = sys.argv[1]; seed = int(sys.argv[2]); out = sys.argv[3]; os.makedirs(out, exist_ok=True)
  K = opt('--K', 512, int); rhos = [float(v) for v in opt('--rhos', '0.1,0.05,0.02,0', str).split(',')]
  sig = opt('--sig', 1.0); iters = opt('--iters', 100, int); mix = opt('--mix', 1.0)
  t = P.T.TASKS[name](seed); N, nu = t.horizon, t.nu
  vg, roll, base, names = P.build(t, K, mix=mix)
  lb, ub = (np.asarray(b, float) for b in t.u_bounds)
  bounds = list(zip(np.tile(lb, N), np.tile(ub, N)))
  U = np.zeros((N, nu)); log = []; best = (P.metric(t, P.sim_true(t, U)[-1]), U.copy(), 'start')
  m = t.model; wq = [m.joint(j).qposadr[0] for j in ('wx', 'wy', 'wz')]
  a = m.joint('cubeA').qposadr[0] if 'cubeA' in [m.joint(i).name for i in range(m.njnt)] else None
  tic = time.time()
  for rho in rhos:
    e = jp.asarray(base * sig); r = jp.asarray(rho); nev = [0]
    def fg(z):
      nev[0] += 1
      J, G = vg(jp.asarray(z.reshape(N, nu)), e, r)
      return float(J), np.asarray(G, float).ravel()
    res = minimize(fg, U.ravel(), jac=True, method='L-BFGS-B', bounds=bounds, options=dict(maxiter=iters, maxfun=3 * iters))
    U = res.x.reshape(N, nu)
    X = P.sim_true(t, U); tm = P.metric(t, X[-1])
    if tm < best[0]:
      best = (tm, U.copy(), f'rho{rho:g}')
    # where did the wrist / object go (true law)?
    kmin = int(np.argmin(np.linalg.norm(X[:, wq[:2]] - X[0, a:a + 2], axis=1))) if a is not None else 0
    row = dict(rho=rho, J=round(float(res.fun), 4), true=round(tm, 4), nit=int(res.nit), nfev=nev[0], msg=str(res.message)[:40],
               wrist_closest_xy=round(float(np.linalg.norm(X[kmin, wq[:2]] - X[0, a:a + 2])), 3) if a is not None else None,
               wrist_z_at_closest=round(float(X[kmin, wq[2]]), 3), cube_z_max=round(float(X[:, a + 2].max()), 3) if a is not None else None,
               cube_final=np.round(X[-1, a:a + 3], 3).tolist() if a is not None else None, t=round(time.time() - tic, 1))
    log.append(row); print(json.dumps(row), flush=True)
    np.savez(os.path.join(out, f'{name}_s{seed}_mix{mix:g}_rho{rho:g}.npz'), us=U)
  final = dict(task=name, seed=seed, K=K, mix=mix, rhos=rhos, sig=sig, best_true=best[0], best_at=best[2], ok=bool(best[0] < 0.01), log=log)
  print(json.dumps(final), flush=True)
  with open(os.path.join(out, 'smooth_opt.jsonl'), 'a') as f:
    f.write(json.dumps(final) + '\n')


if __name__ == '__main__':
  main()
