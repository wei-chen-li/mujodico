"""S1 dev: time cold IPOPT vs solve_hybrid on dumped specs in one process (hybrid process setup as auto_e2e)."""
import os, sys, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import alpas_screen as AS, jax
import plan as PL, abstract as AB
from scene import Scene, load_task
from kin import Kin
jax.config.update('jax_default_device', jax.devices('cpu')[0])
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd); idx = [int(v) for v in sys.argv[2].split(',')]
D = pickle.load(open(os.path.join(PL.RES_DIR, 's1', f'specs_{nm}_{seed}.pkl'), 'rb'))
S = Scene(load_task(nm, seed)); K_ = Kin(S, 2000); AM = AB.AbstractModel(S, K_); T = D['T']
specs = [dict(on=D['specs'][j // 2]['on'], env=D['specs'][j // 2]['envs'][j % 2], pts=D['specs'][j // 2]['pts'], nrm=D['specs'][j // 2]['nrm'], grasp0=D['specs'][j // 2]['grasp0'],
              objp0=[p for p, _ in D['specs'][j // 2]['npath']], objR0=[R for _, R in D['specs'][j // 2]['npath']]) for j in idx]
AS.prewarm(AM, T, specs[0]['on'].shape[0])
for sp in specs:
    t = time.perf_counter(); r = AS.cold(AM, sp, T); print('cold (prewarm running)', r['status'][:12], r['iters'], f'{time.perf_counter() - t:.1f}s', flush=True)
for sp in specs:
    t = time.perf_counter(); r = AS.cold(AM, sp, T); print('cold', r['status'][:12], r['iters'], f'{time.perf_counter() - t:.1f}s', flush=True)
t = time.perf_counter(); al = AS.solve_batch(AM, specs, T, log=None); print(f'ALPAS batch {time.perf_counter() - t:.1f}s', [f"{s['pinf']:.1e}" for s in al], flush=True)
for sp in specs:
    t = time.perf_counter(); r = AS.cold(AM, sp, T); print('cold after ALPAS', r['status'][:12], r['iters'], f'{time.perf_counter() - t:.1f}s', flush=True)
