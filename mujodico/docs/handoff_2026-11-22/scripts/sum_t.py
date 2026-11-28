"""Summary table of trust_ratio_rs.py / c1_accept.py rows: per (task, label).
usage: sum_t.py <file.jsonl> [more files]"""
import sys, json
from collections import defaultdict
import numpy as np

rows = []
for f in sys.argv[1:]:
  rows += [json.loads(l) for l in open(f) if l.strip()]
g = defaultdict(list)
for r in rows:
  g[(r['task'], r['label'])].append(r)
print(f'{"task":34s} {"label":18s} {"n":>3s} {"ok":>3s} {"its med":>7s} {"max":>4s} {"its@.01":>7s} {"t med":>6s} {"p90":>6s} {"max":>6s} {"tot":>6s} {"goal med":>8s} {"max":>7s}  split solve/true/retr/lqr (s, median)')
for (t, l), rs in sorted(g.items()):
  its = np.array([r['it'] for r in rs]); tm = np.array([r['time'] for r in rs])
  ok = sum(r['true_ok'] for r in rs); gl = np.array([r['true_goal'] for r in rs])
  io = [r.get('its_ok') for r in rs if r.get('its_ok') is not None]
  sp = ''
  if all('timing' in r for r in rs):
    sp = '/'.join(f"{np.median([r['timing'].get(k, 0) for r in rs]):.2f}" for k in ('solve', 'true', 'retr', 'lqr'))
  print(f'{t[:34]:34s} {l[:18]:18s} {len(rs):3d} {ok:3d} {np.median(its):7.1f} {its.max():4d} '
        f'{(np.median(io) if io else np.nan):7.1f} {np.median(tm):6.2f} {np.percentile(tm, 90):6.2f} {tm.max():6.2f} '
        f'{tm.sum():6.0f} {np.median(gl):8.4f} {gl.max():7.4f}  {sp}')
