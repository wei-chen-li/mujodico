"""Run wvcp in-process with wall-clock accounting of the main pieces (synchronous timing).
usage: walltime.py <wvcp args...>"""
import sys, os, time, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = ['wvcp.py'] + sys.argv[1:]
import numpy as np
import wvcp
wvcp.A = wvcp.ap.parse_args(sys.argv[1:])
from mujodico.trajopt._src.fatrop_ref import ippas
from mujodico.examples.methods import IppasLiftedMultipleShooting as M
CALLS = [];
T = collections.Counter(); N = collections.Counter(); IT = collections.Counter()
def wrap(obj, name, key, its=False):
  f = getattr(obj, name)
  def g(*a, **k):
    t = time.perf_counter(); r = f(*a, **k)
    if hasattr(r, 'cur'):
      np.asarray(r.cur.x); IT[key] += int(r.it)
      CALLS.append((int(r.it), time.perf_counter() - t, int(r.status), int(r.n_resto), [int(v) for v in np.asarray(r.stats)]))
    T[key] += time.perf_counter() - t; N[key] += 1
    return r
  setattr(obj, name, g)
wrap(ippas.IpPasSolver, 'solve', 'ippas.solve')
wrap(M, 'rollout', 'rollout')
wrap(M, 'update', 'method.update')
wrap(M, '__init__', 'method.__init__')
wrap(M, 'objective', 'objective')
wrap(M, 'physics_forces', 'physics_forces')
wrap(wvcp, 'window_task', 'window_task')
wrap(wvcp, 'cost', 'cost')
t0 = time.perf_counter(); wvcp.main(); tot = time.perf_counter() - t0
print(f'TOTAL {tot:.1f} s')
for k in sorted(T, key=lambda k: -T[k]):
  extra = f', {IT[k]} its, {T[k]/max(IT[k],1)*1e3:.1f} ms/it' if IT[k] else ''
  print(f'  {k:18s} {T[k]:7.1f} s  {N[k]:5d} calls  {T[k]/N[k]*1e3:7.1f} ms/call{extra}')

import json
with open(os.environ.get('CALLS_OUT', '/dev/null'), 'w') as f: json.dump(CALLS, f)
