"""Open-loop sensitivity of the final object angle to an angular-velocity kick at step k (true law).
gain_k = d theta_N / d omega_k  (seconds), by central finite differences along the plan's controls.
Also reports the 'impulse gain': d theta_N per unit angular impulse at step k (= gain_k / I_eff).
usage: sens.py <Task> <npz prefix> <seeds comma> <out.json>
"""
import sys, os, json
import numpy as np, jax, jax.numpy as jp
from mujodico.examples.benchmark_ippas import make_task
from mujodico.examples.methods import IppasLiftedMultipleShooting
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hard_tasks  # noqa

name, prefix, seeds, out = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(',')], sys.argv[4]
res = {}
truem = None
for seed in seeds:
  task = make_task(name, seed)
  if truem is None: truem = IppasLiftedMultipleShooting(task)
  else: truem.update(task)
  z = np.load(f'{prefix}_{name}_{seed}.npz')
  xs, us = z['xs'], z['us']
  m = task.model; nq = m.nq
  # rotational object dof = hinge with goal weight
  rot = [i for i in range(nq) if task.Q[i, i] > 0 and m.jnt_type[np.nonzero(m.jnt_qposadr == i)[0][0]] == 3][0]
  vi = nq + int(m.jnt_dofadr[np.nonzero(m.jnt_qposadr == rot)[0][0]])
  N = us.shape[0]
  # full-horizon rollout from a kicked state at k: pad by replaying the plan's states before k
  # (rollout from xs[k] with us[k:], shapes vary -> jit per length; use a coarse grid of k)
  ks = list(range(0, N, max(1, N // 20)))
  g = []
  base, _ = truem.rollout(xs[0], us, 0.0)
  d = 1e-3
  for k in ks:
    xk = base[k].copy()
    xp = xk.copy(); xp[vi] += d
    xm = xk.copy(); xm[vi] -= d
    # roll from step k with the remaining controls (pad controls to fixed length N for one compile)
    up = np.concatenate([us[k:], np.zeros((k, us.shape[1]))])
    rp, _ = truem.rollout(xp, up, 0.0); rm, _ = truem.rollout(xm, up, 0.0)
    g.append(float((rp[N - k, rot] - rm[N - k, rot]) / (2 * d)))
  res[seed] = dict(ks=ks, gain=g, t=[k * m.opt.timestep for k in ks])
  print(seed, ' '.join(f'{v:.2g}' for v in g), flush=True)
json.dump(res, open(out, 'w'))
