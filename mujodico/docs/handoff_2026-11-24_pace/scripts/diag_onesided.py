import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, mujoco, jax
import plan_check as PC, closure as CL, bench_tasks as T
from simtools import sim_true
R = [json.loads(l) for l in open('../results/closure/diag_misses_k.jsonl')]
B = [r for r in R if r['k_near'] is not None and r['k_straddle'] is None]
tot = dict(top=0, side=0); per = []
for r in B:
  D = '../results/closure/plans_e31' if r['lab'] in ('K03', 'K1') else '../results/closure/plans_e32'
  t = T.TASKS['GripperCubeLift'](r['seed']); m = t.model; o = CL.Closure(t).O[0]
  X = sim_true(t, np.load(f"{D}/{r['lab']}_GripperCubeLift_{r['seed']}.npz")['us']); d = mujoco.MjData(m)
  c = dict(top=0, side=0); jaws = []
  jl, jr = (m.jnt_qposadr[m.joint(j).id] for j in ('jl', 'jr'))
  for k in range(len(X)):
    d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
    for g, (dist, n) in zip(o['geoms'], PC._gaps(m, d, o['geoms'], o['obj_geoms'])):
      if dist < 0.005:
        c['top' if n[2] < -0.7 else 'side'] += 1
    jaws.append(min(X[k, jl], X[k, jr]))
  tot['top'] += c['top']; tot['side'] += c['side']
  per.append((r['lab'], r['seed'], c, round(float(np.median(jaws)), 3)))
print('pad-steps within 5 mm in one-sided misses:', tot)
for p in per: print(' ', p)
