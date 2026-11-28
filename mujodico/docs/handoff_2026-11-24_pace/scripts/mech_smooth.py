"""HANDOFF_model_homotopy.md 6.1: why does joint-speed smoothness help discovery?  KJ1 against K03, stored plans and rows.
C1 gentle contact: cube speed at the first pad contact (gap < 2 mm), cube displacement before the first opposed contact
   (true-law rollouts of the returned plans).
C2 conditioning: in the best round's LFDDP trace (columns it, sig, boosts, J, r, r_inc, alpha, reg): share of full steps
   (alpha 1), median regularization, number of trace rows until the true metric first drops below the round's start.
C3 (rows with r_round0 only; new runs): true metric / class of the plan entering the first LPEC round.
usage: mech_smooth.py <plan_dir> <rows.jsonl> <out.json>"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np, mujoco, jax
jax.config.update('jax_enable_x64', True)
import bench_tasks as T, closure as CL, plan_check as PC
from simtools import sim_true, metric

D, ROWS, OUT = sys.argv[1:4]
GAINED = [1, 3, 5, 8, 10, 13, 16]


def contact_stats(t, us):
  m = t.model; o = CL.Closure(t).O[0]; X = sim_true(t, us); d = mujoco.MjData(m)
  qa = m.jnt_qposadr[m.joint('cubeA').id]; va = m.nq + m.jnt_dofadr[m.joint('cubeA').id]
  k_touch = None; k_opp = None
  for k in range(len(X)):
    d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
    gp = PC._gaps(m, d, o['geoms'], o['obj_geoms'])
    near = [g[1] for g in gp if g[0] < 0.002]
    if near and k_touch is None: k_touch = k
    if any(np.dot(near[i], near[j]) < -0.5 for i in range(len(near)) for j in range(i + 1, len(near))):
      k_opp = k; break
  sp = None if k_touch is None else float(np.linalg.norm(X[min(k_touch + 1, len(X) - 1), va:va + 3]))
  kk = k_opp if k_opp is not None else len(X) - 1
  disp = float(np.linalg.norm(X[kk, qa:qa + 3] - X[0, qa:qa + 3])) if k_touch is not None else None
  return dict(metric=round(metric(t, X[-1]), 4), k_touch=k_touch, k_opp=k_opp, speed_after_touch=sp, disp_before_opp=disp)


rows = {}
for l in open(ROWS):
  r = json.loads(l)
  if r['task'] == 'GripperCubeLift' and r['label'] in ('KJ1', 'K03'):
    rows[(r['label'], r['seed'])] = r
res = dict(C1={}, C2={})
for lab in ('KJ1', 'K03'):
  c1 = []; c2 = []
  for s in range(20):
    p = os.path.join(D, f'{lab}_GripperCubeLift_{s}.npz')
    r = rows.get((lab, s))
    if os.path.exists(p):
      st = contact_stats(T.TASKS['GripperCubeLift'](s), np.load(p)['us']); st['seed'] = s; c1.append(st)
      print(lab, s, st, flush=True)
    if r is not None and r.get('trace'):
      tr = np.array([row[:8] for row in r['trace']], float)
      acc = tr[:, 6]
      r0 = tr[0, 5]; first = next((i for i in range(len(tr)) if tr[i, 5] < r0 - 1e-6), None)
      c2.append(dict(seed=s, full_step_share=float(np.mean(acc == 1.0)), reg_median=float(np.median(tr[:, 7])), rows_to_first_drop=first,
                     n_trace=len(tr), lpec_rounds=len(r.get('lpec') or [])))
  res['C1'][lab] = c1; res['C2'][lab] = c2


def med(v):
  v = [x for x in v if x is not None]
  return float(np.median(v)) if v else None


summ = {}
for lab in ('KJ1', 'K03'):
  for grp, ss in (('gained', GAINED), ('all', list(range(20)))):
    c1 = [x for x in res['C1'][lab] if x['seed'] in ss]; c2 = [x for x in res['C2'][lab] if x['seed'] in ss]
    summ[f'{lab}_{grp}'] = dict(n=len(c1), speed_after_touch=med([x['speed_after_touch'] for x in c1]),
                                disp_before_opp=med([x['disp_before_opp'] for x in c1]),
                                full_step_share=med([x['full_step_share'] for x in c2]), reg_median=med([x['reg_median'] for x in c2]),
                                rows_to_first_drop=med([x['rows_to_first_drop'] for x in c2]))
res['summary'] = summ
for k, v in summ.items():
  print(k, v)
json.dump(res, open(OUT, 'w'), indent=1)
