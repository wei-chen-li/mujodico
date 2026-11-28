"""Per-stage statistics of the priced-LMS rows (the evidence table in ../HANDOFF.md section 1).
usage: stage_stats.py [rows.jsonl]   (default: the 2026-11-21 P2 rows)"""
import collections, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, '../../handoff_2026-11-14/followup/results/pricing_2026-11-21/ippas/priced_lms_P2.jsonl')
rows = [json.loads(l) for l in open(F) if l.strip()]
by = collections.defaultdict(list)
for r in rows:
  by[r['task']].append(r)
for task, rs in by.items():
  a_ok = b_clean = cap = tot = 0
  ghostfree = collections.defaultdict(lambda: [0, 0, 0])   # smoothing -> [phases, own rollout hits, true law hits too]
  for r in rs:
    h = r['hist']
    A = [x for x in h if x['tag'] == 'A']; B = [x for x in h if x['tag'] == 'B']
    a_ok += A[-1]['goal'] < 0.005                                   # stage A: ghost-inclusive rollout reaches the goal
    b_clean += (not B) or (B[-1]['ghost_frac'] < 1e-3 and B[-1]['goal'] < 0.01)   # stage B: ghost priced out, goal held
    tot += len(h); cap += sum(x['status'] == 'max_iter' for x in h)
    for x in h:
      if x['ghost_frac'] < 1e-3 and np.isfinite(x['goal']):
        g = ghostfree[x['smoothing']]
        g[0] += 1; g[1] += x['goal'] < 0.01; g[2] += (x['goal'] < 0.01) and (x.get('probe', np.inf) < 0.01)
  print(f"{task}: n {len(rs)} | stage A reaches goal {a_ok} | stage B clean exit {b_clean} | true-law ok "
        f"{sum(r['true_ok'] for r in rs)} | best verified phase ok {sum((r.get('best_true') or 9) < 0.01 for r in rs)} | "
        f"phases at iteration cap {cap}/{tot} | median iterations {int(np.median([r['it'] for r in rs]))}")
  for sm in sorted(ghostfree, reverse=True):
    g = ghostfree[sm]
    print(f"    ghost-free phases at smoothing x{sm:g}: {g[0]}, own rollout hits goal {g[1]}, of those true law hits {g[2]}")
