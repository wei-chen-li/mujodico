import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, plan as PL, lp as L, refine as RF
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd)
S = Scene(load_task(nm, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=12)
prior = np.load(os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz'))['a']
t = time.perf_counter(); joint = L.joint_at_stage(B); print('joint stage LP', round(time.perf_counter() - t, 1), 's', flush=True)
IKs = PL.IK(S, K_)
for name, J in (('marginal', None), ('conditional', joint)):
    C = PL.sample_grasps(B, prior, np.random.default_rng(seed), 32, joint=J); nik = nref = 0
    for c in C:
        Bc = PL.for_sequence(B, c); rmf, sl = PL.mode_fixed(Bc, c); X, errs, cps, path = PL.ik_plan(S, K_, Bc, c, IKs, r_mf=rmf)
        if errs.max() > PL.IK_TOL: continue
        nik += 1; Xr, cr, fw, viol = RF.refine_plan(IKs, S, Bc, c, X, path, B['mu'] * (1 + L.MARGIN), Bc['k_lift'])
        nref += viol <= PL.REF_TOL
    print(f'{name:12s} candidates {len(C)}  IK-feasible {nik}  refinement-accepted {nref}', flush=True)
