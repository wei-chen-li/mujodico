import os, sys, time, cProfile, pstats
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp as L
from scene import Scene, load_task
from kin import Kin
S = Scene(load_task('GripperCubeLift', 40)); K = Kin(S, 1500); B = L.build(S, K, N=int(sys.argv[1]), Kreg=int(sys.argv[2]))
print('regions', len(B['R']), 'supports', len(B['support']['points']), 'N', B['N'], flush=True)
pr = cProfile.Profile(); t = time.perf_counter(); pr.enable(); r = L.solve(B); pr.disable()
print('total', round(time.perf_counter() - t, 1), 's  status', r['status'], 'nvar', r.get('nvar'), 'lp time (s field)', r.get('s'), flush=True)
pstats.Stats(pr).sort_stats('cumulative').print_stats(12)
