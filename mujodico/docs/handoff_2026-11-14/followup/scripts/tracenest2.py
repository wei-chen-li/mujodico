"""Nesting tree of while/cond thunks: host wall time, #syncs (D2H), #launch events, and GPU busy time of the kernels they launched."""
import sys, gzip, json, glob, collections, re
f = glob.glob(sys.argv[1] + '/**/*.trace.json.gz', recursive=True)[0]
MAXD = int(sys.argv[2]) if len(sys.argv) > 2 else 8
NIT = float(sys.argv[3]) if len(sys.argv) > 3 else 1
ev = json.load(gzip.open(f))['traceEvents']
pn = {e['pid']: e['args']['name'] for e in ev if e.get('ph') == 'M' and e.get('name') == 'process_name'}
tn = {(e['pid'], e['tid']): e['args']['name'] for e in ev if e.get('ph') == 'M' and e.get('name') == 'thread_name'}
gpu = collections.defaultdict(float); gkn = collections.Counter(); gname = collections.defaultdict(collections.Counter)
for e in ev:
  if e.get('ph') == 'X' and pn.get(e['pid'], '').startswith('/device') and 'correlation_id' in e.get('args', {}):
    cid = e['args']['correlation_id']; gpu[cid] += e['dur']; gkn[cid] += 1
    gname[cid][e['name'][:40]] += e['dur']
H = sorted([e for e in ev if e.get('ph') == 'X' and tn.get((e['pid'], e['tid'])) == 'python'], key=lambda e: (e['ts'], -e['dur']))
agg = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0.0, 0]); kn = collections.defaultdict(collections.Counter)
stack = []; seen = set()
for e in H:
  while stack and e['ts'] >= stack[-1][0]['ts'] + stack[-1][0]['dur']: stack.pop()
  n = e['name']
  path = tuple(s[1] for s in stack)
  if re.match(r'(while|cond)\.', n):
    p = path + (n,); a = agg[p]; a[0] += 1; a[1] += e['dur']; stack.append((e, n)); continue
  cid = e.get('args', {}).get('correlation_id')
  if cid is None or cid in seen: continue
  seen.add(cid)
  for i in range(len(path) + 1):
    a = agg[path[:i] if i else ('ROOT',)] if i == 0 else agg[path[:i]]
    a[3] += 1; a[4] += gpu.get(cid, 0); a[5] += gkn.get(cid, 0)
    if n == 'MemcpyD2H': a[2] += 1
  for k, v in gname[cid].items(): kn[path][k] += v
print(f'per-iteration (/{NIT:g}); host=wall in thunk; gpu=busy of launched kernels')
for p in sorted(agg):
  if len(p) <= MAXD:
    c, d, h, l, g, k = agg[p]
    if d > 3000 * NIT / 25 or p == ('ROOT',):
      print(f"{'  '*(len(p)-1)}{p[-1]:20s} {c/NIT:6.1f}x host={d/1e3/NIT:6.2f} ms gpu={g/1e3/NIT:6.2f} ms syncs={h/NIT:6.1f} launches={l/NIT:6.0f} kernels={k/NIT:6.0f}")
if len(sys.argv) > 4:
  for p in sorted(kn, key=lambda p: -sum(kn[p].values()))[:12]:
    print(p[-3:], [(k, round(v / 1e3 / NIT, 2)) for k, v in kn[p].most_common(5)])
