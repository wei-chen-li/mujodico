import json, sys, collections
rows=[json.loads(l) for l in open(sys.argv[1])]
for r in rows: print(f"{r['label']:>8} {r['seed']:3d} goal={r['goal']:.4f} ok={int(r['ok'])} valid={int(r['valid'])} resid={r['resid']:.1e} far={r['far_frac']:.3f} nc={r['ncont']:3d} vmax={r['vmax']:.2f} {r['status']:>18} it={r['it']} t={r['time']:.1f}")
