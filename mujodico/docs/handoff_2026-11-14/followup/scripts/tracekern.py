"""GPU kernel time by kernel name and by op_name scope (for non-graph kernels) within a subtree prefix."""
import sys, gzip, json, glob, collections, re
f = glob.glob(sys.argv[1] + '/**/*.trace.json.gz', recursive=True)[0]; NIT = float(sys.argv[2])
ev = json.load(gzip.open(f))['traceEvents']
pn = {e['pid']: e['args']['name'] for e in ev if e.get('ph') == 'M' and e.get('name') == 'process_name'}
K = [e for e in ev if e.get('ph') == 'X' and pn.get(e['pid'], '').startswith('/device')]
t = collections.Counter(); c = collections.Counter(); sc = collections.Counter()
for e in K:
  n = re.sub(r'_\d+$', '', e['name'][:45]); t[n] += e['dur']; c[n] += 1
  op = e['args'].get('name', '')
  if op:
    op = re.sub(r'jit\(_solve_impl\)/', '', op); op = re.sub(r'/while/body/', '/W/', op); op = re.sub(r'branch_(\d)_fun', r'b\1', op)
    sc[op[:150]] += e['dur']
tot = sum(t.values())
print(f'total GPU {tot/1e3/NIT:.2f} ms/it')
for n, v in t.most_common(30): print(f'{v/1e3/NIT:7.3f} ms {c[n]/NIT:7.1f}x {n}')
print('\nby scope (library kernels):')
for n, v in sc.most_common(15): print(f'{v/1e3/NIT:7.3f} ms {n}')
