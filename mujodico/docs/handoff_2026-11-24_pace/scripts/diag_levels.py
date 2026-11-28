"""Per-level diagnostic of a closure_ssqn plan file: for each us_L<i>, roll out the smoothed law (at the level's sigma,
ffm) and the true law; print every 5th knot: wrist xyz, jaw openings, min pad gap (A0), closure s (ell 1 cm and level ell),
cube displacement.  usage: diag_levels.py <Task> <seed> <plan.npz> <row-label-jsonl> """
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax, jax.numpy as jp
from closure_ssqn import ClosureSSQN
import closure as CL, bench_tasks as T
from simtools import sim_true
name, seed, path, rowf = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
lab = os.path.basename(path).split('_')[0]
row = [json.loads(l) for l in open(rowf) if json.loads(l)['label'] == lab and json.loads(l)['seed'] == seed][0]
t = T.TASKS[name](seed); m = t.model; C = CL.Closure(t)
S = ClosureSSQN(t, C, ffm=row['ffm'])
P = np.load(path)
a = m.jnt_qposadr[m.joint('cubeA').id]; w = m.jnt_qposadr[m.joint('wx').id]; jl = m.jnt_qposadr[m.joint('jl').id]; jr = m.jnt_qposadr[m.joint('jr').id]
sc = jax.jit(lambda x, e: C.scores(x, e)[0][0])
def gap(x):
  d = jax.jit(lambda q: None)
for i, (s, ell, g, wt) in enumerate(row['ladder']):
  k = f'us_L{i}'
  if k not in P: break
  U = P[k]
  Xs, _ = S.lms._rollout(jp.asarray(t.x_0), jp.asarray(U), jp.asarray(S.base * s)); Xs = np.asarray(Xs)
  Xt = sim_true(t, U)
  print(f'== level {i} sig {s} ell {ell} w {wt}')
  for kk in range(0, t.horizon + 1, 5):
    for tag, X in (('plan', Xs), ('true', Xt)):
      x = X[kk]
      print(f'  k{kk:2d} {tag} wrist {np.round(x[w:w+3]-X[0,a:a+3],3)} jaws {x[jl]:.3f}/{x[jr]:.3f} s1cm {float(sc(jp.asarray(x),0.01)):.2f} '
            f's_ell {float(sc(jp.asarray(x),ell)):.2f} cube_d {np.round(x[a:a+3]-X[0,a:a+3],3)}')
