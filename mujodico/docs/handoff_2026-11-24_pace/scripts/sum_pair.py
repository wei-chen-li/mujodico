"""usage: sum_pair.py <rows.jsonl...>  -- per (label, task): n, solved, solved seeds; paired vs a reference arm per task"""
import sys, json, collections
R = {}
for f in sys.argv[1:]:
  for l in open(f):
    try: r = json.loads(l)
    except Exception: continue
    if 'label' in r and 'seed' in r: R[(r['label'], r['task'], r['seed'])] = r
by = collections.defaultdict(dict)
for (l, t, s), r in R.items():
  m = r.get('true_metric', r.get('true_goal'))
  by[(l, t)][s] = (m is not None and m < 0.01)
REF = {'KJ1c': 'K03c', 'J1': 'B0', 'CKJ1': 'CK03', 'KJ3': 'K03', 'KJ1v': 'K03', 'KJ1': 'K03'}
for (l, t), d in sorted(by.items()):
  line = f'{t:24s} {l:8s} n {len(d):2d} solved {sum(d.values()):2d}  {sorted(s for s, v in d.items() if v)}'
  if l in REF:
    ref = {s: v for (l2, t2), dd in by.items() if l2 == REF[l] for s, v in dd.items()}
    ss = [s for s in d if s in ref]
    if ss: line += f'  | vs {REF[l]} paired n {len(ss)}: {sum(d[s] for s in ss)} vs {sum(ref[s] for s in ss)}'
  print(line)
