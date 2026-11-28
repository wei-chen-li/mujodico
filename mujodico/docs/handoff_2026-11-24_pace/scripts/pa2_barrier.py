"""P-A2 (HANDOFF_model_homotopy.md 4.5): planning objective (task cost of the smoothed single-shooting rollout, NO closure
term) along the straight control-space line stalled plan (alpha 0) -> scripted witness (alpha 1), with the rounding patch
at blur g in {0, 0.5, 1}, sigma 1 / 0.1 / 0.01.  Records the first-step slope and the barrier (max J on the line - J at
the plan).  The witness is only a reference direction.
Plans: B0 and J1 stalls (no closure), classified here like diag_misses: A no pad within 5 mm; B one-sided (near, never
opposed), split B-top (the near pad's push normal is vertical) / B-side; others skipped.
usage: pa2_barrier.py <plan_dir> <out.jsonl> [labels=B0,J1]"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ['IPPAS_EXPORT'] = ''
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-22', 'scripts'))
import numpy as np, jax, jax.numpy as jp, mujoco
jax.config.update('jax_enable_x64', True)
import closure_ssqn as CS, closure as CL, bench_tasks as T, witnesses as W, plan_check as PC, round_patch as RP
from simtools import sim_true, metric
from mujodico.mjx._src import collision_driver as CD
from mujodico.mjx._src.types import GeomType
K = (GeomType.SPHERE, GeomType.BOX); ORIG = CD._COLLISION_FUNC[K]
D, OUT = sys.argv[1], sys.argv[2]
LABS = (sys.argv[3] if len(sys.argv) > 3 else 'B0,J1').split(',')
TASK = os.environ.get('PA2_TASK', 'GripperCubeLift')
GS = [float(v) for v in os.environ.get('PA2_GS', '0,0.5,1').split(',')]


def classify(t, us):
  m = t.model; o = CL.Closure(t).O[0]; X = sim_true(t, us); r = metric(t, X[-1]); d = mujoco.MjData(m)
  k_near = None; strad = None; nz = []
  for k in range(len(X)):
    d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
    gp = PC._gaps(m, d, o['geoms'], o['obj_geoms'])
    near = [g[1] for g in gp if g[0] < 0.005]
    if near and k_near is None: k_near = k
    opp = any(np.dot(near[i], near[j]) < -0.5 for i in range(len(near)) for j in range(i + 1, len(near)))
    if opp and strad is None: strad = k
    if near and not opp: nz += [abs(float(n[2])) for n in near]
  if r < 0.01: return r, 'solved'
  if k_near is None: return r, 'A'
  if strad is None: return r, 'B-top' if np.median(nz) > 0.7 else 'B-side'
  return r, 'other'


cands = []
for lab in LABS:
  for s in range(20):
    p = os.path.join(D, f'{lab}_{TASK}_{s}.npz')
    if not os.path.exists(p): continue
    P = np.load(p); us = P['us_work'] if 'us_work' in P.files else P['us']
    t = T.TASKS[TASK](s); r, c = classify(t, us)
    print('class', lab, s, c, round(r, 3), flush=True)
    cands.append((c, lab, s, p))
want = {'A': 2, 'B-top': 2, 'B-side': 3}
sel = []
for c, n in want.items():
  sel += [x for x in cands if x[0] == c][:n]
print('selected', [(c, lab, s) for c, lab, s, _ in sel], flush=True)
al = np.linspace(0, 1, 21)
for g in GS:
  CD._COLLISION_FUNC[K] = ORIG if g == 0 else RP.make_collider(ORIG, dict(g=g, gj=0.0, scope='robot', mode='in'))
  for c, lab, s, p in sel:
    t = T.TASKS[TASK](s); S = CS.ClosureSSQN(t, CL.Closure(t))
    P = np.load(p); U0 = P['us_work'] if 'us_work' in P.files else P['us']; U1 = W.WITNESS[TASK](t)
    row = dict(task=TASK, g=g, cls=c, lab=lab, seed=s, alpha=al.tolist(), J={})
    for sig in (1.0, 0.1, 0.01):
      Js = []
      for a in al:
        (v, aux), _ = S.vg(jp.asarray(((1 - a) * U0 + a * U1).ravel()), jp.asarray(S.base * sig), jp.asarray(0.05), jp.asarray(0.0), jp.asarray(0.0), jp.asarray(0.0))
        Js.append(round(float(aux[0]), 4))
      J = np.array(Js); row['J'][str(sig)] = Js
      row[f'slope{sig:g}'] = round(float(J[1] - J[0]), 4); row[f'barrier{sig:g}'] = round(float(J.max() - J[0]), 4)
      row[f'argmax{sig:g}'] = float(al[J.argmax()])
    print(json.dumps({k: v for k, v in row.items() if k not in ('J', 'alpha')}), flush=True)
    with open(OUT, 'a') as fh: fh.write(json.dumps(row) + '\n')
