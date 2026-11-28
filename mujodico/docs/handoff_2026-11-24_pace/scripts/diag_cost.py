"""Planning-objective breakdown (task stage + control + terminal cost, true-law rollout) of plans vs the witness.
usage: diag_cost.py <Task> <seed> <plan.npz> [<plan.npz> ...]"""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, witnesses as W
from simtools import sim_true, metric
from mujodico.examples.methods import util
name, seed = sys.argv[1], int(sys.argv[2])
t = T.TASKS[name](seed)
Q, Qf, R, g, ur = map(jp.asarray, (t.Q, t.Qf, t.R, t.x_goal, t.u_ref)); qi = t.quaternion_w_idxs
def J(us):
  X = sim_true(t, us)
  st = float(sum(util.state_cost(Q, g, jp.asarray(x), qi) for x in X[:-1]))
  cu = float(sum(util.control_cost(R, ur, jp.asarray(u)) for u in us))
  tf = float(util.state_cost(Qf, g, jp.asarray(X[-1]), qi))
  return st, cu, tf, metric(t, X[-1])
for tag, us in [('witness', W.WITNESS[name](t))] + [(os.path.basename(p), np.load(p)['us']) for p in sys.argv[3:]]:
  st, cu, tf, mt = J(us)
  print(f"{tag:28s} stage {st:7.3f}  control {cu:7.3f}  terminal {tf:7.3f}  total {st+cu+tf:7.3f}  metric {mt:.4f}")
print('do-nothing:', ' '.join(f'{v:.3f}' for v in J(np.zeros((t.horizon, t.nu)))))
