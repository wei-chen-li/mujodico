"""HiGHS (per-stage, CPU) vs batched PDHG (GPU) on the same stage LPs: objective, activities, slack per stage."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp as L
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); Kreg = int(sys.argv[2]); tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
S = Scene(load_task(nm, int(sd or 0))); K = Kin(S, 3000); B = L.build(S, K, Kreg=Kreg)
t = time.perf_counter(); h = [L._stage((B, k))[1] for k in range(B['N'])]; th = time.perf_counter() - t
g = L.solve_decomposed_gpu(B, tol=tol)
print(f'{nm} K{Kreg}: HiGHS serial {th:.1f} s (sum of stage solves {sum(r["s"] for r in h):.1f} s) | PDHG {g["t_solve"]:.1f} s, {g["pdhg"]["iters"]} it, converged {int(g["pdhg"]["done"].sum())}/{B["N"]}')
for k in range(B['N']):
    ah, ag = h[k]['a'][0], g['a'][k]
    print(f'  k {k:2d}  obj HiGHS {h[k]["obj"]:9.4f}  PDHG {g["obj"][k]:9.4f}  slack {float(np.sum(h[k]["slack"])):.3f} / {g["slack"][k]:.3f}  '
          f'max |a diff| {np.abs(ah - ag).max():.3f}  top region per slot H {list(ah.argmax(1))} G {list(ag.argmax(1))}')
