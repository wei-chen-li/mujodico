"""Print homotopy.py traces compactly.  usage: htrace.py <file.jsonl> <label> [seeds 0,1]"""
import sys, json
f, lab = sys.argv[1:3]
seeds = None if len(sys.argv) < 4 else [int(s) for s in sys.argv[3].split(',')]
for l in open(f):
  r = json.loads(l)
  if r['label'] != lab or (seeds is not None and r['seed'] not in seeds):
    continue
  print(f"{r['task']} {lab} seed {r['seed']}: best {r['true_goal']:.4f} at it {r['it_best']}, ok {r['true_ok']}, its {r['it']}, {r['reason']}, {r['time']:.1f} s")
  print('    it    mu      sig     plan     true    cons     dyn   alpha mode resto')
  for q in r['trace']:
    print(f"   {q['it']:3d} {q['mu_orig']:.1e} {q['sig']:.4f} {q['plan']:8.4f} {q['true']:8.4f} {q['cons']:.1e} {q['dyn']:.1e} {q['alpha']:.2f} {q['mode']:3d} {q['n_resto']:3d}")
