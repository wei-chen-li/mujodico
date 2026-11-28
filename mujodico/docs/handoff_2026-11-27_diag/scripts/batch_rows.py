"""Rows of the diag batches: per label, solved (metric at T < 0.01) / n, median time, and residual-exploration events.
usage: python3 batch_rows.py <results dir> [...]   (reads <dir>/logs/log_*.txt rows; one row per (label, task, seed), last wins)"""
import sys, json, glob, os, statistics as st
rows = {}
for d in sys.argv[1:]:
  for f in glob.glob(os.path.join(d, 'logs', 'log_*.txt')):
    for l in open(f, errors='ignore'):
      if l.startswith('{'):
        try:
          r = json.loads(l)
        except Exception:
          continue
        if 'true_ok' in r:
          rows[(r['label'], r['task'], r['seed'])] = r
lab = {}
for (l, t, s), r in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][2])):
  lab.setdefault((l, t), []).append(r)
for (l, t), R in sorted(lab.items()):
  ok = [r['seed'] for r in R if r['true_ok']]; miss = [r['seed'] for r in R if not r['true_ok']]
  ev = [e for r in R for e in r.get('events', []) if str(e[0]).startswith('resid')]
  print(f"{l:9s} {t:26s} solved {len(ok):2d}/{len(R):2d}  median t {st.median([r['time'] for r in R]):6.0f} s  misses {miss}")
  for r in R:
    es = [e for e in r.get('events', []) if str(e[0]).startswith(('resid', 'rs-'))]
    if es:
      print(f"    s{r['seed']}: r {r['true_goal']:.4f} {'OK' if r['true_ok'] else 'miss'} | {es}")
