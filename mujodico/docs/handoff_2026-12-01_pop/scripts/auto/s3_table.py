"""S3 final table. usage: s3_table.py AUTO_LABEL POLISH_LABEL  (auto rows: results/auto/bench.jsonl summaries; polish and dt/2
rows: results/auto/s3pol/{s3pol,fine,fine_backbone,fine_S3AP_PushBox2d}.jsonl; full pipeline per seed = auto if solved, else polish)."""
import json, sys, glob
A, PL = sys.argv[1], sys.argv[2]; R = 'mujodico/docs/handoff_2026-12-01_pop/results/auto/'
def rows(f):
    out = []
    for l in open(f):
        try: out.append(json.loads(l))
        except Exception: pass
    return out
auto = {(r['task'], r['seed']): r for r in rows(R + 'bench.jsonl') if r.get('summary') and r.get('label') == A}
fine = {}
for f in glob.glob(R + 's3pol/fine*.jsonl'):
    for r in rows(f):
        if 'final' in r: fine[(r['label'], r['task'], r['seed'])] = r
pol = {(r['task'], r['seed']): r for r in rows(R + 's3pol/s3pol.jsonl') if r.get('label') == PL}
BB = {'PushBox2d': ['GN2W6', 'S3BB'], 'PushSphere2d': ['GN2W6'], 'PushT2dHard': ['TW6'], 'FingersSphere2dRandomizedHard': ['S3BB']}
for t in ['PushSphere2d', 'PushBox2d', 'PushT2dHard', 'FingersSphere2dRandomizedHard']:
    a = [auto.get((t, s)) for s in range(8)]; p = [fine.get((PL, t, s)) for s in range(8)]
    b = [next((fine[(L, t, s)] for L in BB[t] if (L, t, s) in fine), None) for s in range(8)]
    full = []
    for s in range(8):
        if a[s] and a[s]['ok']: full.append(dict(ok=True, robust=a[s]['robust'], final=a[s]['final']))
        elif p[s]: full.append(p[s])
        else: full.append(None)
    c = lambda xs, k: sum(1 for x in xs if x and x.get(k))
    fm = lambda xs: ' '.join(f"{x['final']:.4f}" if x and x.get('final') is not None else '-' for x in xs)
    wall = sorted(x['wall'] for x in a if x)
    print(f"{t}: auto {c(a,'ok')}/8 robust {c(a,'robust')} (wall med {wall[len(wall)//2] if wall else 0:.0f}s) [{fm(a)}] | +polish {c(full,'ok')}/8 robust {c(full,'robust')} [{fm(full)}] | backbone {c(b,'ok')}/8 robust {c(b,'robust')}")
