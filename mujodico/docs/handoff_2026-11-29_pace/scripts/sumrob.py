"""Summarise judged rows in results/robust: per label, n, robust solves (true_ok, valid, fine_goal < 0.01), near (< 0.05).
usage: sumrob.py [label ...]"""
import json, sys, collections, os
D = os.path.join(os.path.dirname(__file__), '..', 'results', 'robust')
A = collections.defaultdict(dict)
for f in ('c.jsonl', 'full.jsonl'):
  p = os.path.join(D, f)
  if not os.path.exists(p): continue
  for l in open(p):
    r = json.loads(l)
    if len(sys.argv) > 1 and r['label'] not in sys.argv[1:]: continue
    A[r['label']][r['seed']] = r
for k, v in A.items():
  rows = [v[s] for s in sorted(v)]
  key = lambda r: max(r.get('true_goal', r.get('metric_T', 9)) or 9, r.get('fine_goal') or 0)
  rob = [r for r in rows if r.get('true_ok') and r.get('valid', True) and key(r) < 0.01]
  near = [r for r in rows if key(r) < 0.05]
  print(f"{k}: n {len(rows)} robust {len(rob)} near<0.05 {len(near)} | " + ' '.join(f"s{r['seed']}:{key(r):.3g}" for r in rows)
        + f" | mean {sum(r['time'] for r in rows) / len(rows):.0f}s/seed", flush=True)
