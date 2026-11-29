"""Per-arm solve counts with Wilson 95% intervals, and paired (same-seed) comparisons, from result rows.
usage: stats.py <rows.jsonl ...> [--task T] [--labels A,B,...] [--pair A:B ...]"""
import sys, json, math, collections
args = sys.argv[1:]; files = [a for a in args if a.endswith('.jsonl')]
task = args[args.index('--task') + 1] if '--task' in args else None
labs = args[args.index('--labels') + 1].split(',') if '--labels' in args else None
pairs = [args[i + 1].split(':') for i, a in enumerate(args) if a == '--pair']
R = collections.defaultdict(dict)
for f in files:
  for l in open(f):
    if not l.startswith('{'): continue
    r = json.loads(l)
    if task and r['task'] != task: continue
    R[r['label']][r['seed']] = bool(r['true_ok'])
def wilson(k, n, z=1.96):
  if n == 0: return (0, 0)
  p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return (max(0, c - h), min(1, c + h))
for lab in (labs or sorted(R)):
  if lab not in R: continue
  d = R[lab]; k = sum(d.values()); n = len(d); lo, hi = wilson(k, n)
  print(f'{lab:12s} {k:2d}/{n:2d}  95% CI [{lo:.2f}, {hi:.2f}]  solved seeds {sorted(s for s, v in d.items() if v)}')
for a, b in pairs:
  sh = sorted(set(R[a]) & set(R[b])); ab = sum(R[a][s] and not R[b][s] for s in sh); ba = sum(R[b][s] and not R[a][s] for s in sh)
  # exact two-sided McNemar (binomial on discordant pairs)
  n = ab + ba; p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(ab, ba) + 1)) / 2 ** n) if n else 1.0
  print(f'pair {a} vs {b}: {len(sh)} shared seeds, {a}-only {ab}, {b}-only {ba}, McNemar p = {p:.3f}')
