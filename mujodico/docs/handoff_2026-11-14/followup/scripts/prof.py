"""Run wvcp.py under JAX compile-event timing.  usage: prof.py <wvcp args...>"""
import sys, os, time, runpy, collections, json, atexit
import jax, jax.monitoring as mon
T = collections.defaultdict(float); C = collections.Counter(); t0 = time.perf_counter()
def lis(ev, d, **kw): T[ev] += d; C[ev] += 1
mon.register_event_duration_secs_listener(lis)
def ev(e, **kw): C[e] += 1
mon.register_event_listener(ev)
def dump():
  wall = time.perf_counter() - t0
  keep = {k: (round(v, 1), C[k]) for k, v in sorted(T.items(), key=lambda x: -x[1]) if v > 0.5}
  hits = {k: C[k] for k in C if 'cache' in k}
  print('PROF', json.dumps(dict(wall=round(wall, 1), durations=keep, cache=hits)), flush=True)
atexit.register(dump)
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wvcp.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
