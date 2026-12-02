"""S3 table: per label/task, solved / robust / finals / wall from results/auto/bench.jsonl summaries (last row per seed)."""
import json, sys, collections
rows = {}
for l in open('mujodico/docs/handoff_2026-12-01_pop/results/auto/bench.jsonl'):
    try: r = json.loads(l)
    except Exception: continue
    if r.get('summary') and r.get('label') in sys.argv[1:]: rows[(r['label'], r['task'], r['seed'])] = r
by = collections.defaultdict(list)
for (L, t, s), r in sorted(rows.items()): by[(L, t)].append(r)
for (L, t), rs in by.items():
    f = lambda v: 'none' if v is None else f'{v:.4f}'
    print(f"{L:8s} {t:32s} solved {sum(r['ok'] for r in rs)}/{len(rs)} robust {sum(r['robust'] for r in rs)} | " + ' '.join(f"s{r['seed']}:{f(r['final'])}" for r in rs)
          + f" | wall med {sorted(r['wall'] for r in rs)[len(rs)//2]:.0f}s")
