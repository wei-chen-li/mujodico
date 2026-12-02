import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
import plan as PL, lp as L, refine as RF
from scene import Scene, load_task
from kin import Kin, slot_core
np.set_printoptions(precision=4, suppress=True, linewidth=200)
S = Scene(load_task('AllegroPenBoardLift20', 0)); K_ = Kin(S, 2000); B = L.build(S, K_, Kreg=12); m = S.m
prior = np.load(os.path.join(PL.RES_DIR, 'lp_AllegroPenBoardLift20_0_K12.npz'))['a']
C = PL.sample_grasps(B, prior, np.random.default_rng(0), 32); IKs = PL.IK(S, K_)
for cand in C[:6]:
    Bc = PL.for_sequence(B, cand); X, errs, cps, path = PL.ik_plan(S, K_, Bc, cand, IKs)
    if errs.max() > PL.IK_TOL: continue
    k = Bc['k_lift']; IKs.set(X[k + 1], path[k + 1]); og = S.objects[0]['geoms']
    print('k', k, 'obj geoms', [m.geom(g).name for g in og], 'obj pos', path[k + 1][0])
    for i, g in enumerate(B['slots']):
        if cand[k, i] < len(B['R']):
            ft = np.zeros(6); dist = [mujoco.mj_geomDistance(m, IKs.d, g, e, 0.1, ft) for e in og]
            c, r = slot_core(m, IKs.d, g, 9); print('  slot', g, m.geom(g).name, 'type', m.geom_type[g], 'dist to obj geoms', np.round(dist, 4), 'core mid', c[4], 'radius', r, 'pair', RF._pair(m, IKs.d, g, og)[0])
    break
print('--- refine test')
for cand in C[:10]:
    Bc = PL.for_sequence(B, cand); X, errs, cps, path = PL.ik_plan(S, K_, Bc, cand, IKs)
    if errs.max() > PL.IK_TOL: continue
    Xr, cr, fw, viol = RF.refine_plan(IKs, S, Bc, cand, X, path, B['mu'] * (1 + L.MARGIN), Bc['k_lift'])
    print('cand', [list(map(int, set(cand[:, i]))) for i in range(cand.shape[1])], 'viol', round(viol, 4))
