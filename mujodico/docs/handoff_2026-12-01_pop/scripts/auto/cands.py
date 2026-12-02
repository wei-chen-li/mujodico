import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, plan as PL, lp as L
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd or 0)
S = Scene(load_task(nm, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=12)
prior = np.load(os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz'))['a']
C = PL.sample_sequences(prior, B['reach'].min(1), np.random.default_rng(seed), 32)
print('LP k_lift', B['k_lift'], 'reach per slot', B['reach'].min(1))
for c in C:
    Bc = PL.for_sequence(B, c); r, sl = PL.mode_fixed(Bc, c)
    print(f'slack {sl:7.3f}  k_lift {Bc["k_lift"]:2d}  first contacts {[int(np.argmax(c[:, i] < 12)) if (c[:, i] < 12).any() else None for i in range(c.shape[1])]}  regions at end {list(c[-1])}')
