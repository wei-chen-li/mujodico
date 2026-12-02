"""E0 reach-value table and the per-family decision of HANDOFF section 4 (E0 'Decisions').
usage: loc_e0_table.py ROWS.jsonl ...  [MODE_REQ env: opp (default) | up]
Per incumbent and smoothing multiplier: V_local / V_best at each eps, |g0|, mode at the best 2h delta.
Intended mode (fixed before looking at results): an opposed pair of loaded robot contacts of different bodies (n_i.n_j < -0.7)
for grasp families (cube lift, stack, Allegro bar, pen, eraser); a loaded tool-target contact whose force on the target points
up (n_z > 0.5) for the spatula (MODE_REQ=up).  Pass per incumbent: V_best(2h) >= 0.20 and intended mode and no exploit."""
import sys, json, os, collections

MODE_REQ = os.environ.get('MODE_REQ', 'opp')
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip()]
fam = collections.defaultdict(list)
EPS = ['0.5h', '1h', '2h', '4h', 'unb']
print(f"{'task':22s} {'seed':>4s} {'U':34s} {'x':>3s} {'J0':>8s} {'|g0|':>7s} | " + ' '.join(f'{e:>11s}' for e in EPS) +
      ' | mode@2h                         | pass')
for r in rows:
  e = r['eps']; md = r['mode']['2h']; mu = r['mode']['unb']
  intended = (md['opp_min'] is not None and md['opp_min'] < -0.7) if MODE_REQ == 'opp' else (md['up_max'] or -1) > 0.5
  ok = e['2h']['V_best'] >= 0.20 and intended and not md['exploit']
  plateau = e['2h']['V_local'] < 0.5 * e['2h']['V_best'] if e['2h']['V_best'] > 0.02 else False
  vu = e['unb']['V_best']
  pick = next((k for k in EPS if vu > 0 and e[k]['V_best'] >= 0.8 * vu), None)
  fam[(r['task'], r['mult'])].append(dict(ok=ok, plateau=plateau, pick=pick, big_only=(e['2h']['V_best'] < 0.2 and e['4h']['V_best'] >= 0.2),
                                          exploit=md['exploit'] or mu['exploit'], intended=intended))
  print(f"{r['task'][:22]:22s} {r['seed']:4d} {r['U'][:34]:34s} {r['mult']:3g} {r['J0']:8.3g} {r['g0']:7.2g} | " +
        ' '.join(f"{e[k]['V_local']:+.2f}/{e[k]['V_best']:+.2f}" for k in EPS) +
        f" | opp {md['opp_min'] if md['opp_min'] is None else round(md['opp_min'], 2)!s:5s} up {md['up_max'] if md['up_max'] is None else round(md['up_max'], 2)!s:5s} "
        f"ld {md['loaded_steps']:3d} {','.join(md['faces']):9s}{' X' if md['exploit'] else ''} | {'PASS' if ok else '-'}"
        f"{' plateau' if plateau else ''}  unb:{','.join(mu['faces'])} opp {mu['opp_min'] if mu['opp_min'] is None else round(mu['opp_min'], 2)}")
print('\nper family (task, smoothing x):  pass / n   plateau   value only at >= 4h   exploit   eps reaching 80% of V_best(unb)')
for k, v in fam.items():
  print(f"  {k[0]:26s} x{k[1]:<4g} {sum(x['ok'] for x in v)}/{len(v)}   {sum(x['plateau'] for x in v)}   "
        f"{sum(x['big_only'] for x in v)}   {sum(x['exploit'] for x in v)}   {collections.Counter(x['pick'] for x in v).most_common()}")
