"""E-D2 (HANDOFF_model_homotopy.md 7.2): does the robustness score rho measure what the juggle statistics measure?
For every solved plan in a juggle-stats file, rho at several alphas; AUC of rho for 'steady' (no drop and held >= 90%
while lifted) vs the rest; per-arm median rho.
usage: robust_stats.py <plan_dir> <juggle.jsonl> <out.jsonl> [alphas=0.05,0.1,0.2,0.3] [perturb=force|offset|shift]"""
import os, sys, json, collections
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'handoff_2026-11-23_bench', 'scripts'))
import numpy as np
import bench_tasks as T
from robust_judge import RobustJudge
from simtools import metric

D, JUG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
AL = [float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0.05,0.1,0.2,0.3').split(',')]
CAPS = ('CJK', 'CKJ1', 'CK03', 'CB0', 'CJKc', 'CK03c', 'CB0c', 'CKJ1c')


def task_of(lab):
  return 'GripperCapsuleLift' if lab in CAPS or lab.startswith('C') and not lab.startswith('C30') else 'GripperCubeLift'


def auc(pos, neg):
  if not pos or not neg:
    return None
  s = 0.0
  for p in pos:
    for n in neg:
      s += 1.0 if p > n else 0.5 if p == n else 0.0
  return s / (len(pos) * len(neg))


rows = []
done = set()
if os.path.exists(OUT):
  for l in open(OUT):
    r = json.loads(l); rows.append(r); done.add((r['lab'], r['seed']))
for l in open(JUG):
  try:
    j = json.loads(l)
  except Exception:
    continue
  if not isinstance(j, dict) or (j['lab'], j['seed']) in done:
    continue
  name = task_of(j['lab'])
  p = os.path.join(D, f"{j['lab']}_{name}_{j['seed']}.npz")
  if not os.path.exists(p):
    print('missing', p, flush=True); continue
  t = T.TASKS[name](j['seed']); us = np.load(p)['us']; J = RobustJudge(t)
  m0 = metric(t, J.rollout(us)[-1])
  r = dict(lab=j['lab'], seed=j['seed'], task=name, metric=round(m0, 5), metric_jug=j.get('metric'),
           steady=bool(j.get('drops', 1) == 0 and j.get('held_while_lifted', 0) >= 0.9),
           drops=j.get('drops'), rev=j.get('wrist_reversals'), held=j.get('held_while_lifted'))
  for a in AL:
    s = J.score(us, a); r[f'rho{a:g}'] = s['rho']; r[f'worst{a:g}'] = round(s['worst'], 4)
  rows.append(r); done.add((r['lab'], r['seed']))
  print(json.dumps(r), flush=True)
  with open(OUT, 'a') as fh:
    fh.write(json.dumps(r) + '\n')

sol = [r for r in rows if r['metric'] < 0.01]
print(f'\n{len(sol)} solved plans ({sum(r["steady"] for r in sol)} steady); metric check vs juggle file: max |diff| '
      f'{max(abs(r["metric"] - (r["metric_jug"] or r["metric"])) for r in sol):.4f}')
for a in AL:
  k = f'rho{a:g}'
  pos = [r[k] for r in sol if r['steady']]; neg = [r[k] for r in sol if not r['steady']]
  by = collections.defaultdict(list)
  for r in sol:
    by[r['lab']].append(r[k])
  print(f'alpha {a:g}: AUC(steady) {auc(pos, neg)}  median rho steady {np.median(pos) if pos else None} other {np.median(neg) if neg else None}')
  print('   per arm median rho (n):', {lab: (round(float(np.median(v)), 2), len(v)) for lab, v in sorted(by.items())})
