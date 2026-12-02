"""Aggregate a py-spy raw (collapsed) profile of an lfddp_v_dump_rs.py run: main thread only, bucketed by the deepest
driver frame (function + line) and by a coarse category.  usage: spy_agg.py <file.raw> [top=25]"""
import sys, re, collections
f = sys.argv[1]; top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
DRV = 'lfddp_v_dump_rs.py'
by_line = collections.Counter(); by_cat = collections.Counter(); tot = 0
CATS = [  # first match wins, checked over the frames BELOW the deepest driver frame plus that frame's text
  ('compile/trace', ('compile_or_get_cached', 'backend_compile', 'trace_to_jaxpr', 'lower_jaxpr', '_cached_lowering', 'batching.py', 'partial_eval')),
  ('IP solver chunk', ('resume', 'HomotopyIpPas', 'hs_export.py', '_run (')),
  ('LQR read-out (lin+tvlqr+rollouts)', ('readout_ip', '_tvlqr', 'S._lin', '_lin (')),
  ('true-law rollouts', ('true_both', 'true_eval', 'true_one', '_troll', 'tg (')),
  ('re-projection', ('reproj',)),
  ('dump / host copies', ('_dump', 'pickle')),
  ('LFDDP (bwd/fwd/ls)', ('_bwd', '_fwd', '_ls', 'line_search')),
]
for ln in open(f):
  ln = ln.rstrip('\n')
  if not ln or ' ' not in ln: continue
  stack, n = ln.rsplit(' ', 1)
  try: n = int(n)
  except ValueError: continue
  frames = stack.split(';')
  if not any('plfv_dump.py' in fr for fr in frames[:4]): continue   # main thread only (rooted in the driver script)
  tot += n
  idx = [i for i, fr in enumerate(frames) if DRV in fr]
  if not idx:
    by_line['(outside driver) ' + frames[-1][:80]] += n; by_cat['other'] += n; continue
  d = idx[-1]; key = re.sub(r'\s+', ' ', frames[d])
  callee = frames[d + 1] if d + 1 < len(frames) else ''
  by_line[f'{key}  ->  {callee[:70]}'] += n
  below = ' '.join(frames[d:])
  if 'ArrayImpl.__int__' in callee and 'explore' in key:   # it_ip = it_off + int(Sip.it): blocks on the async IP chunk
    by_cat['IP solver chunk (async wait at int(Sip.it))'] += n; continue
  cat = next((c for c, pats in CATS if any(p in below for p in pats)), 'other driver')
  by_cat[cat] += n
print(f'{f}: {tot} main-thread samples')
for c, n in by_cat.most_common(): print(f'  {100 * n / max(tot, 1):5.1f}%  {c}')
print('top driver lines:')
for k, n in by_line.most_common(top): print(f'  {100 * n / max(tot, 1):5.1f}%  {k}')
