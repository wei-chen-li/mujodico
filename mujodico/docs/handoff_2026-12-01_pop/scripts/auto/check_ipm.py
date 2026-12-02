import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lp as L, plan as PL, lp_ipm
from scene import Scene, load_task
from kin import Kin
for seed in (40, 41):
    S = Scene(load_task('GripperCubeLift', seed)); K = Kin(S, 2000); B = L.build(S, K, Kreg=12)
    for rep in range(2):
        t = time.perf_counter(); r = lp_ipm.solve_decomposed_ipm(B); dt = time.perf_counter() - t
        print(f'seed {seed} rep {rep}: status {r["status"]} {dt:.1f} s (build {r.get("t_build", 0):.1f}, solve {r.get("t_solve", 0):.1f}) slack {np.sum(r["slack"]):.2e}', flush=True)
    ref = os.path.join(PL.RES_DIR, f'lp_GripperCubeLift_{seed}_K12.npz')
    if os.path.exists(ref): print(f'  max |a_ipm - a_highs| = {np.abs(r["a"] - np.load(ref)["a"]).max():.4f}', flush=True)
