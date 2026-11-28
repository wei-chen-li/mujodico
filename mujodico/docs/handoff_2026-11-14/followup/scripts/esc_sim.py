"""Simulate full-cap escalation policies on an --esc-diag log (every full-cap candidate logged).
For each escalated window: half-cap candidates [0:n], full-cap candidates [n:] in the same order.
Policies: S2 (full caps in order, stop at first success); best-first (order by half-cap miss);
best-only (only the closest half-cap candidate); each with an optional skip cutoff c on the
closest half-cap miss.  Reports escalation time and windows rescued / lost vs S2."""
import json, sys, collections
TOL = 0.01
rows = [json.loads(l) for l in open(sys.argv[1])]
W = collections.defaultdict(list)
for r in rows:
  for w in r['windows']:
    n = w.get('escalated_at') if 'H' in w else None
    if n is None: continue
    t = [0.0] + w['cand_t']; d = [t[i + 1] - t[i] for i in range(len(w['cand_t']))]
    half = w['cand_miss'][:n]; full = w['cand_miss'][n:]; dfull = d[n:]
    W[r['task']].append((half, full, dfull, sum(d[:n])))
def run(order, full, dfull):
  t = 0
  for i in order:
    t += dfull[i]
    if full[i] <= TOL: return t, True
  return t, False
for task, ws in W.items():
  print(f'{task}: {len(ws)} escalated windows, half-cap passes {sum(h for *_, h in ws):.0f} s')
  for name in ('S2', 'best-first', 'best-only'):
    for c in (None, 1.0, 0.3, 0.1, 0.05, 0.03):
      T = 0; ok = 0
      for half, full, dfull, _ in ws:
        if c is not None and min(half) > c: continue
        k = len(full)
        order = list(range(k)) if name == 'S2' else sorted(range(k), key=lambda i: half[i])
        if name == 'best-only': order = order[:1]
        t, s = run(order, full, dfull); T += t; ok += s
      print(f'  {name:10s} cutoff {str(c):5s}: escalation {T:6.0f} s, rescued {ok}')
  print('  windows (closest half-cap miss -> full-cap misses):')
  for half, full, *_ in sorted(ws, key=lambda q: min(q[0])):
    print(f'    {min(half):.4f}  half {half}  full {full}')
