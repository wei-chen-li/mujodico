import sys, json, collections
rows=[json.loads(l) for l in sys.stdin if l.startswith('{')]
by=collections.defaultdict(list)
for r in rows: by[(r['task'],r['label'])].append(r)
for k,v in sorted(by.items()):
  v.sort(key=lambda r:r['seed'])
  print(k[0], k[1], len(v), 'solved', sum(r['true_ok'] for r in v), ' '.join(f"s{r['seed']}:{r['true_goal']:.3f}" for r in v), 'mean t', round(sum(r['time'] for r in v)/len(v)))
