import json, sys, collections
rows=[json.loads(l) for l in open(sys.argv[1])]
g=collections.defaultdict(list)
for r in rows: g[r['label']].append(r)
for k,v in g.items():
    n=len(v); ok=sum(r['ok'] for r in v); va=sum(r['valid'] for r in v)
    ghost=sum(r['ok'] and r['far_frac']>=0.05 for r in v); inc=sum(r['ok'] and r['resid']>=0.05 for r in v)
    t=sorted(r['time'] for r in v)[n//2]
    print(f"{k:>10} n={n:2d} ok={ok:2d} valid={va:2d} ok-but-ghost={ghost:2d} ok-but-inconsistent={inc:2d} resto_failed={sum(r['status']=='restoration_failed' for r in v):2d} median_t={t:.1f}s")
