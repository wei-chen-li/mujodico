import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, plan as PL, lp as L, abstract as AB
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd)
S = Scene(load_task(nm, seed)); K_ = Kin(S, 2000); B = L.build(S, K_, Kreg=12); m = S.m
t = time.perf_counter(); AM = AB.AbstractModel(S, K_); print('build', round(time.perf_counter() - t, 1), 's base', m.body(AM.base).name, 'above', [m.joint(j).name for j in AM.j_above], 'below', len(AM.j_below), 'slots', [m.geom(g).name or g for g in AM.slots], 'rigid', len(AM.rigid), 'supports', len(AM.sup), flush=True)
for g in AM.slots: mu_, U, lo, hi = AM.reach[g]; print('  reach extent (mm)', m.geom(g).name or g, np.round(1e3 * (hi - lo), 1).tolist())
prior = np.load(os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz'))['a']; Pn = len(B['R'])
C = PL.sample_grasps(B, prior, np.random.default_rng(seed), 64); ok = 0; t = time.perf_counter()
for c in C:
    nrm = np.array([B['R'][c[-1, i]]['n'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
    ok += AM.static_grasp(c[-1] < Pn, nrm)[0]
print(f'static grasp: {ok}/{len(C)} reachable and holdable ({time.perf_counter() - t:.1f} s)', flush=True)
