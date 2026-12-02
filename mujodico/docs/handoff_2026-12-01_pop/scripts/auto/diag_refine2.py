import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
import plan as PL, lp as L, refine as RF
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task
from kin import Kin
np.set_printoptions(precision=3, suppress=True, linewidth=230)
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd)
S = Scene(load_task(nm, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=12); m = S.m
prior = np.load(os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz'))['a']
C = PL.sample_grasps(B, prior, np.random.default_rng(seed), 32)
sc = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c), c) for c in C), key=lambda z: z[0][1] + PL.LATE_W * PL.for_sequence(B, z[1])['k_lift'] + PL.SPREAD_W * PL.closing_spread(B, z[1]))
IKs = PL.IK(S, K_); o = S.objects[0]; mg = 9.81 * o['mass']
for (r_mf, sl), cand in sc:
    Bc = PL.for_sequence(B, cand); X, errs, cps, path = PL.ik_plan(S, K_, Bc, cand, IKs, r_mf=r_mf)
    if errs.max() > PL.IK_TOL: continue
    Xr, cps_r, fws, viol = RF.refine_plan(IKs, S, Bc, cand, X, path, B['mu'] * (1 + L.MARGIN), Bc['k_lift'])
    if viol <= PL.REF_TOL: break
print('mg', round(mg, 3), 'k_lift', Bc['k_lift'], 'viol', viol, 'contacts', [sorted(set(map(int, cand[:, i]))) for i in range(cand.shape[1])])
for k in range(cand.shape[0]):
    fk = {i: np.round(fws[(k, i)], 3) for i in range(cand.shape[1]) if (k, i) in fws}
    print(f'knot {k + 1:2d} |X_ref - X_ik| max {np.abs(Xr[k + 1] - X[k + 1]).max():.3f} (wrist {np.abs(Xr[k + 1] - X[k + 1])[:6].max():.3f})  forces {fk}')
cps2 = {**cps, **cps_r}
us, Q, tw = PL.controls(S, Bc, IKs, Xr, cand, r_mf, cps2, path, forces=fws)
us0, Q0, _ = PL.controls(S, Bc, IKs, Xr, cand, r_mf, cps2, path, forces={k: 0 * v for k, v in fws.items()})
ffo = np.abs(Q - Q0).max(0); print('feed-forward joint offsets max per joint', np.round(ffo, 3))
Xs = np.asarray(sim_true(S.task, us)); oa = o['qadr']; d = mujoco.MjData(m); vadr = m.jnt_dofadr[m.joint(o['name']).id]
for k in range(0, len(Xs), 10):
    d.qpos[:] = Xs[k, :m.nq]; mujoco.mj_forward(m, d); pen = min([d.contact[c].dist for c in range(d.ncon)] or [0])
    print(f't {k * m.opt.timestep:4.2f} obj z {Xs[k, oa + 2]:.3f} xy {Xs[k, oa:oa + 2]} |v| {np.linalg.norm(Xs[k, m.nq + vadr:m.nq + vadr + 3]):6.2f} deepest {1e3 * pen:6.1f} mm  wrist err {np.abs(Q[min(k, len(Q) - 1), :6] - Xs[k, IKs.qadr[:6]]).max():.3f}')
print('final', metric(S.task, Xs[-1]))
