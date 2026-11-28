"""E12: replay saved R / T histories with a looser stop tolerance (exact: the path before the stop is
unchanged, only the stop moves).  Also 'K more bursts/excursions after the first r < 0.01'.
usage: e12_replay.py <file.jsonl> <label> [task]"""
import sys, json
import numpy as np

f, label = sys.argv[1:3]
task = sys.argv[3] if len(sys.argv) > 3 else None
rows = [json.loads(l) for l in open(f)]
rows = [r for r in rows if r['label'] == label and (task is None or r['task'] == task)]
tols = [0.01, 0.005, 0.003, 0.001]


def events(r):
  """[(iterations used when this incumbent value became known, incumbent goal)] in order."""
  ev = []
  if 'cps' in (r['hist'][0] if r['hist'] else {}):   # T
    used = 0; inc = np.inf
    for h in r['hist']:
      for c in h['cps']:
        if c[2] is not None:
          inc = min(inc, c[2])
          ev.append((used + c[0], inc))
      used += max(h['it'], 1)
      ev.append((used, h['goal']))
  else:                                              # R (c1_accept)
    used = 0; inc = r['hist'][0]['goal']
    for h in r['hist'][1:]:
      used += max(h.get('it', 0), 1)
      if h['acc']:
        inc = h['goal']
      ev.append((used, inc))
  return ev


def units(r):
  """boundaries (iterations) of bursts / excursions."""
  out = []; used = 0
  for h in r['hist'][(0 if 'cps' in r['hist'][0] else 1):]:
    used += max(h.get('it', 0), 1); out.append(used)
  return out


print(f'{label} on {rows[0]["task"] if rows else "?"}: n = {len(rows)}, ok = {sum(r["true_ok"] for r in rows)}')
print('  stop rule            median its   mean its   max its   ok   final goal median/max   est. time median (s)')
tot = np.array([r['it'] for r in rows]); tm = np.array([r['time'] for r in rows])
def rep(name, cut):
  its = np.array([c[0] for c in cut]); g = np.array([c[1] for c in cut])
  ts = tm * its / np.maximum(tot, 1)
  print(f'  {name:20s} {np.median(its):10.1f} {its.mean():10.1f} {its.max():9d} {int((g < 0.01).sum()):4d}   '
        f'{np.median(g):.4f} / {g.max():.4f}            {np.median(ts):.1f}')
rep('as run', [(r['it'], r['true_goal']) for r in rows])
for s in tols:
  cut = []
  for r in rows:
    ev = events(r); hit = [e for e in ev if e[1] <= s]
    cut.append(hit[0] if hit else (r['it'], r['true_goal']))
  rep(f'stop_tol {s}', cut)
for K in (0, 1, 2):
  cut = []
  for r in rows:
    ev = events(r); hit = [e for e in ev if e[1] < 0.01]
    if not hit:
      cut.append((r['it'], r['true_goal'])); continue
    ub = units(r); i0 = next(i for i, u in enumerate(ub) if u >= hit[0][0])
    end = ub[min(i0 + K, len(ub) - 1)]
    g = min([e[1] for e in ev if e[0] <= end])
    cut.append((min(end, r['it']), g))
  rep(f'{K} more after 0.01', cut)
