"""F1 probe: single-shooting task-objective gradient (ssqn.SSQN, planning law) at hold / half approach / pre-grasp,
squeeze off vs on (FFSQ_K0).  Reports |g|/J, the share of wz and grip in -g, and a short line search along -g
(planning objective and true metric at the best step)."""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import ffsq_patch as FF
FF.apply()
import bench_tasks as T
from ssqn import SSQN
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = T.TASKS['GripperCubeLift'](seed); N, nu = t.horizon, t.nu
names = [t.model.actuator(i).name for i in range(nu)]
I = os.path.join(HERE, '..', 'results', 'inits')
starts = {'hold': np.zeros((N, nu)), 'half': np.load(f'{I}/GripperCubeLift_half_s{seed}.npz')['us'], 'pre': np.load(f'{I}/GripperCubeLift_pre_s{seed}.npz')['us']}
if os.environ.get('PROBE_ONLY'): starts = {k: v for k, v in starts.items() if k in os.environ['PROBE_ONLY'].split(',')}
lb, ub = (np.asarray(b) for b in t.u_bounds)
for k0 in [float(v) for v in os.environ.get('PROBE_K0', '0,1,3').split(',')]:
  FF.SPEC.clear(); os.environ['FFSQ_K0'] = str(k0)
  S = SSQN(t)
  for sig in (1.0, 0.1):
    eps = jp.asarray(S.base * sig)
    for nm, U in starts.items():
      J, G = S.vg(jp.asarray(U.ravel()), eps); J = float(J); G = np.asarray(G).reshape(N, nu)
      d = -G / (np.linalg.norm(G) + 1e-30)
      share = {n: round(float(np.sum(d[:, j] ** 2)), 2) for j, n in enumerate(names) if n in ('a_wz', 'a_grip', 'a_grip_r', 'a_wx', 'a_wy')}
      best = (J, 0.0)
      for al in (0.003, 0.01, 0.03, 0.1, 0.3):
        Jt = float(S.vg(jp.asarray(np.clip(U + al * d, lb, ub).ravel()), eps)[0])
        if Jt < best[0]: best = (Jt, al)
      tr = S.true_metric(np.clip(U + best[1] * d, lb, ub)); tr0 = S.true_metric(U)
      print(f'k0 {k0:g} sig {sig:g} {nm:4s}: J {J:8.3f} |g|/J {np.linalg.norm(G)/J:.2e} share {share} ls step {best[1]:g} J drop {100*(J-best[0])/J:5.1f}%  true {tr0:.3f}->{tr:.3f}', flush=True)
