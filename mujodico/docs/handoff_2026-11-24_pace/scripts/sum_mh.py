"""Per-arm read-outs (HANDOFF_model_homotopy.md section 3) from PLF-V rows (last row per task, label, seed).
usage: sum_mh.py <rows.jsonl> [<rows.jsonl> ...] [--seeds a:b] [--labels L1,L2]"""
import sys, json, collections
import numpy as np
args = sys.argv[1:]
seeds = None; labs = None
if '--seeds' in args:
  i = args.index('--seeds'); a, b = (int(v) for v in args[i + 1].split(':')); seeds = set(range(a, b)); del args[i:i + 2]
if '--labels' in args:
  i = args.index('--labels'); labs = args[i + 1].split(','); del args[i:i + 2]
last = {}
for f in args:
  for l in open(f):
    if not l.startswith('{'): continue
    try: r = json.loads(l)
    except Exception: continue
    if seeds is not None and r['seed'] not in seeds: continue
    last[(r['task'], r['label'], r['seed'])] = r
by = collections.defaultdict(list)
for (t, lab, s), r in last.items():
  by[(t, lab)].append(r)
order = sorted(by, key=lambda k: (labs.index(k[1]) if labs and k[1] in labs else 99, k))
print(f"{'task':24s} {'label':8s} {'n':>3s} {'solved':>6s} {'0-LPEC':>6s} {'rnd/run':>7s} {'its(solved)':>11s} {'t_med(min)':>10s} {'t_ok_med':>8s} {'LPEC%':>6s}")
for k in order:
  if labs and k[1] not in labs: continue
  v = sorted(by[k], key=lambda r: r['seed'])
  ok = [r for r in v if r['true_ok']]
  zero = sum(1 for r in ok if not r.get('lpec'))
  rounds = np.mean([len(r.get('lpec') or []) for r in v])
  its = np.median([r['it'] + r['ip_its'] for r in ok]) if ok else float('nan')
  tm = np.median([r['time'] for r in v]) / 60
  tok = np.median([r['t_ok'] for r in ok if r.get('t_ok')]) / 60 if ok else float('nan')
  lp = []
  for r in v:
    tr = sum({e.get('t_round') for e in (r.get('lpec') or []) if e.get('t_round')})
    lp.append(tr / r['time'] if r['time'] else 0)
  print(f"{k[0]:24s} {k[1]:8s} {len(v):3d} {len(ok):6d} {zero:6d} {rounds:7.2f} {its:11.0f} {tm:10.1f} {tok:8.1f} {100 * np.mean(lp):6.0f}")
  print('      ', ' '.join(f"s{r['seed']}:{r['true_goal']:.3f}" for r in v))
