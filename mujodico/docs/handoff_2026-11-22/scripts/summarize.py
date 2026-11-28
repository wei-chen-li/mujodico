"""Tables of section 10 from results/*.jsonl: per (file, task, label) success counts, median time/iterations.
usage: python scripts/summarize.py [results_dir]"""
import json, glob, os, sys, statistics as S, collections
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
rows = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(d, '*.jsonl'))):
  for l in open(f):
    r = json.loads(l)
    rows[(os.path.basename(f), r.get('task'), r.get('label'))].append(r)
print(f"{'file':24s} {'task':36s} {'label':12s} {'n':>3s} {'true_ok':>7s} {'med time':>8s} {'med it':>6s}  misses (seed: true goal)")
for (f, t, l), rs in sorted(rows.items()):
  if 'true_ok' not in rs[0]:
    continue
  ok = sum(bool(r['true_ok']) for r in rs)
  tm = S.median(r['time'] for r in rs) if 'time' in rs[0] else float('nan')
  it = S.median(r['it'] for r in rs) if 'it' in rs[0] else float('nan')
  miss = ' '.join(f"{r['seed']}:{r['true_goal']:.3g}" for r in rs if not r['true_ok'])
  print(f'{f:24s} {t:36s} {l:12s} {len(rs):3d} {ok:7d} {tm:8.1f} {it:6.0f}  {miss[:120]}')
