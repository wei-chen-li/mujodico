"""Attribute backend compiles to the first non-JAX source frame.  usage: prof2.py <wvcp args...>"""
import sys, os, time, runpy, collections, traceback, atexit
import jax.monitoring as mon
T = collections.defaultdict(float); C = collections.Counter()
def lis(ev, d, **kw):
  if ev != '/jax/core/compile/backend_compile_duration': return
  st = traceback.extract_stack()[:-1]
  fr = [f for f in st if '/jax/' not in f.filename and '/jaxlib/' not in f.filename and 'prof2.py' not in f.filename and 'runpy' not in f.filename]
  fr2 = [f for f in fr if '/mjx/' not in f.filename and '/mujoco/' not in f.filename] or fr
  key = ' <- '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in fr2[-3:][::-1])
  T[key] += d; C[key] += 1
mon.register_event_duration_secs_listener(lis)
def dump():
  print('TOTAL', round(sum(T.values()), 1), sum(C.values()))
  for k, v in sorted(T.items(), key=lambda x: -x[1])[:25]: print(f'{v:6.1f}s {C[k]:5d}x {k}')
atexit.register(dump)
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wvcp.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
