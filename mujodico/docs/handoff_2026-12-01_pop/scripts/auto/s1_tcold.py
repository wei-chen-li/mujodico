"""S1 dev: time a cold IPOPT (expand) solve of a dumped spec, optionally after initialising the GPU backend."""
import os, sys, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan as PL, abstract as AB, alpas_screen as AS
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd); j = int(sys.argv[2])
if len(sys.argv) > 3 and sys.argv[3] == 'gpu':
    import jax, jax.numpy as jp; print(jax.devices(), float(jp.ones(3).sum()), flush=True)
D = pickle.load(open(os.path.join(PL.RES_DIR, 's1', f'specs_{nm}_{seed}.pkl'), 'rb'))
S = Scene(load_task(nm, seed)); K_ = Kin(S, 2000); AM = AB.AbstractModel(S, K_); T = D['T']
sp = D['specs'][j // 2]; spec = dict(on=sp['on'], env=sp['envs'][j % 2], pts=sp['pts'], nrm=sp['nrm'], grasp0=sp['grasp0'], objp0=[p for p, _ in sp['npath']], objR0=[R for _, R in sp['npath']])
t = time.perf_counter(); r = AS.cold(AM, spec, T, max_iter=1000); print('cold', r['status'], r['iters'], f'{time.perf_counter() - t:.1f}s', flush=True)
