"""Analyse step_doubling.py output: does the per-step coarse-vs-refined disagreement predict which plans survive refinement?
usage: sd_analyse.py results/sd/p*.jsonl"""
import sys, json, math
import numpy as np

rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
F = ['ep_max', 'ep_med', 'ep_sum', 'ep_tail_max', 'ev_max', 'ev_med', 'ev_sum', 'ev_tail_max', 'eq_max', 'eq_med', 'eqd_max', 'eqd_med',
     'eqd_tail_max']


def auc(pos, neg):   # P(score of a 'bad' plan > score of a 'good' plan); 0.5 = no signal, 1 = perfect
  if not pos or not neg:
    return float('nan')
  s = 0.0
  for a in pos:
    for b in neg:
      s += 1.0 if a > b else (0.5 if a == b else 0.0)
  return s / (len(pos) * len(neg))


def spearman(x, y):
  rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
  return float(np.corrcoef(rx, ry)[0, 1])


def fam(t):
  return ('bar-lift-20' if 'BBarLift20' in t else 'bar-push-20' if 'BBarPush20' in t else 'bar-40' if ('BBar' in t and '40' in t)
          else 'oldbar' if ('BarLiftH' in t or 'CBar' in t) else 'screwdriver' if 'Screwdriver' in t else 'spatula-lift' if 'SpatulaFlipLift' in t
          else 'spatula-flip' if 'SpatulaFlip' in t else 'pen' if 'Pen' in t else 'brush' if 'Brush' in t else t)


sol = [r for r in rows if r['coarse'] == r['coarse'] and r['coarse'] < 0.01 and all(math.isfinite(r[f]) for f in F)]
print(f'{len(rows)} plans analysed; {len(sol)} coarse solves (metric < 0.01)')
for lab_key, name in (('pose_fine', 'POSE-robust at dt/2'), ('rest_fine', 'REST-robust at dt/2')):
  bad = [r for r in sol if not (r[lab_key] < 0.01)]; good = [r for r in sol if r[lab_key] < 0.01]
  print(f'\n== coarse solves: {name}: {len(good)} robust, {len(bad)} not.  AUC = P(error of a non-robust plan > error of a robust plan)')
  print('   feature          ALL   ' + '  '.join(f'{f_[:12]:>12s}' for f_ in sorted({fam(r['task']) for r in sol})))
  fams = sorted({fam(r['task']) for r in sol})
  for f in F:
    a = auc([r[f] for r in bad], [r[f] for r in good])
    per = []
    for fm in fams:
      b_ = [r[f] for r in bad if fam(r['task']) == fm]; g_ = [r[f] for r in good if fam(r['task']) == fm]
      per.append(f'{auc(b_, g_):5.2f}({len(g_)}/{len(b_)})' if b_ and g_ else f'{"-":>12s}')
    print(f'   {f:14s} {a:5.2f}   ' + '  '.join(f'{p:>12s}' for p in per))
# continuous: Spearman of each feature with log10(fine pose metric) over all plans with finite labels (incl. near misses)
fin = [r for r in rows if math.isfinite(r['pose_fine']) and all(math.isfinite(r[f]) for f in F)]
print(f'\n== Spearman rank correlation with log10(pose metric at dt/2), all {len(fin)} plans (coarse < 0.05)')
y = np.log10(np.array([max(r['pose_fine'], 1e-6) for r in fin]))
yc = np.log10(np.array([max(r['coarse'] if r['coarse'] == r['coarse'] else 1.0, 1e-6) for r in fin]))
for f in F:
  x = np.array([r[f] for r in fin])
  print(f'   {f:14s} rho {spearman(x, y):+.2f}   (vs coarse metric: rho {spearman(x, yc):+.2f})')
print(f'   [coarse metric itself vs dt/2 pose metric: rho {spearman(yc, y):+.2f}]')
# distribution and the exploits
print('\n== distribution over coarse solves (min / median / 90% / max) and the exploit plans')
for f in ('ep_max', 'ep_tail_max', 'ev_max', 'ev_tail_max', 'eqd_tail_max'):
  v = np.array([r[f] for r in sol])
  print(f'   {f:14s} {v.min():8.3f} {np.median(v):8.3f} {np.percentile(v, 90):8.3f} {v.max():8.3f}')
for r in rows:
  if r['label'] in ('SPT20N', 'SPSTK10'):
    print(f"   EXPLOIT {r['label']} s{r['seed']}: ep_max {r['ep_max']:.1f} mm (k{r['ep_arg']}) ev_max {r['ev_max']:.2f} m/s (k{r['ev_arg']}) "
          f"ep_tail {r['ep_tail_max']:.2f} ev_tail {r['ev_tail_max']:.3f}; pct of solves' ev_max: "
          f"{100 * np.mean([s['ev_max'] < r['ev_max'] for s in sol]):.0f}%")
# where the max step sits (fraction of horizon)
fr = np.array([r['ev_arg'] / r['N'] for r in sol])
print(f'\n== position of the worst velocity-disagreement step in solves (fraction of horizon): quartiles {np.percentile(fr, [25, 50, 75]).round(2)}')
