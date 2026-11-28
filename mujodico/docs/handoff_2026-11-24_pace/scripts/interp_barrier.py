"""Mechanistic probe of a stalled plan: PLF-V's planning objective (task cost + closure term, as K03: w 0.3, ell 5 cm,
A0) along the straight line in control space from the stalled plan (alpha 0) to the scripted witness (alpha 1), at
sigma 1 / 0.1 / 0.01, split into task and closure parts, plus the true metric at each alpha.  The witness is used ONLY
as a diagnostic reference direction.  usage: interp_barrier.py <seed> <plan.npz> <tag> <out.jsonl>"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import closure_ssqn as CS, closure as CL, bench_tasks as T, witnesses as W
seed, path, tag, out = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
t = T.TASKS['GripperCubeLift'](seed); C = CL.Closure(t); S = CS.ClosureSSQN(t, C)
U0 = np.load(path)['us']; U1 = W.WITNESS['GripperCubeLift'](t)
al = np.linspace(0, 1, 21)
row = dict(seed=seed, tag=tag, plan=os.path.basename(path), alpha=al.tolist(), true=[], J={})
for a in al:
  row['true'].append(round(S.true_metric((1 - a) * U0 + a * U1), 4))
for sig in (1.0, 0.1, 0.01):
  Js = []
  for a in al:
    (v, aux), _ = S.vg(jp.asarray(((1 - a) * U0 + a * U1).ravel()), jp.asarray(S.base * sig), jp.asarray(0.05), jp.asarray(0.0), jp.asarray(0.3), jp.asarray(0.0))
    Js.append([round(float(v), 3), round(float(aux[0]), 3), round(0.3 * float(aux[1]), 3)])
  row['J'][str(sig)] = Js
  J = np.array(Js)[:, 0]
  print(f"{tag} s{seed} sig {sig:g}: J0 {J[0]:.2f} J1 {J[-1]:.2f} max {J.max():.2f} at a={al[J.argmax()]:.2f} barrier {J.max()-J[0]:+.2f}  "
        f"first-step dJ {J[1]-J[0]:+.3f}  task {Js[0][1]:.2f}->{Js[-1][1]:.2f} clos {Js[0][2]:.2f}->{Js[-1][2]:.2f}", flush=True)
print(tag, 'true along path:', row['true'], flush=True)
with open(out, 'a') as fh: fh.write(json.dumps(row) + '\n')
