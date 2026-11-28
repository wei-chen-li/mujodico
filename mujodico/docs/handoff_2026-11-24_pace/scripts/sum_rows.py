"""Summarize result rows (closure_ssqn / PLF-V): per label counts of solved, carried, classes."""
import sys, json, glob, collections
rows = []
for pat in sys.argv[1:]:
  for f in glob.glob(pat):
    for l in open(f):
      if l.startswith('{'):
        try: rows.append(json.loads(l))
        except Exception: pass
by = collections.defaultdict(list)
for r in rows:
  by[(r['task'], r['label'])].append(r)
for k, v in sorted(by.items()):
  v.sort(key=lambda r: r['seed'])
  ok = sum(r['true_ok'] for r in v); car = sum(bool(r.get('carried_ok')) for r in v)
  cls = collections.Counter(r.get('check', {}).get('cls') for r in v)
  print(f"{k[0]:18s} {k[1]:10s} n {len(v):2d} solved {ok:2d} carried_ok {car:2d}  cls {dict(cls)}  held_lv {[r.get('held_level') for r in v]}")
  print('     ', ' '.join(f"s{r['seed']}:{r['true_goal']:.3f}" for r in v))
