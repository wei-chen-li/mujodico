import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
import plan as PL, lp as L
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task
from kin import Kin, slot_core
np.set_printoptions(precision=3, suppress=True, linewidth=220)
S = Scene(load_task('GripperCubeLift', 40)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=12); m = S.m
print('actuators', [(a['name'], a['joint'], a['kind'], a['gain']) for a in S.actuators])
print('u_offset', getattr(S.task, 'u_offset', None), 'u_ref', np.round(S.task.u_ref, 3))
prior = np.load(os.path.join(PL.RES_DIR, 'lp_GripperCubeLift_40_K12.npz'))['a']
C = PL.sample_sequences(prior, B['reach'].min(1), np.random.default_rng(40), 32)
(r_mf, sl), cand = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c), c) for c in C), key=lambda z: z[0][1])[0]
Bc = PL.for_sequence(B, cand); IKs = PL.IK(S, K_); X, errs, cps, path = PL.ik_plan(S, K_, Bc, cand, IKs, r_mf=r_mf)
print('IK joints', [m.joint(j).name for j in IKs.joints], 'k_lift', Bc['k_lift'], 'contacts', {m.geom(B['slots'][i]).name: list(cand[:, i]) for i in range(cand.shape[1])})
us, Q, tw = PL.controls(S, Bc, IKs, X, cand, r_mf, cps, path)
Xs = np.asarray(sim_true(S.task, us)); oa = S.objects[0]['qadr']; d = mujoco.MjData(m); og = S.objects[0]['geoms']; ft = np.zeros(6)
for k in range(0, S.task.horizon + 1, 6):
    kn = min(np.searchsorted(np.arange(16) * S.task.horizon * m.opt.timestep / 15, k * m.opt.timestep), 15)
    d.qpos[:] = Xs[k, :m.nq]; mujoco.mj_kinematics(m, d)
    dist = [round(1e3 * mujoco.mj_geomDistance(m, d, g, og[0], 0.05, ft), 1) for g in B['slots']]
    print(f't {k * m.opt.timestep:4.2f} plan q {X[kn]} | sim q {Xs[k, IKs.qadr]} | ctrl {us[min(k, len(us) - 1)]} | cube z {Xs[k, oa + 2]:.3f} | pad-cube mm {dist}')
print('--- knots')
for k in range(len(X)):
    asg = {m.geom(B['slots'][i]).name: int(cand[k - 1, i]) for i in range(cand.shape[1])} if k > 0 else {}
    print(f'knot {k:2d} q {X[k]} err {errs[k - 1] if k > 0 else 0:.4f} assign {asg} obj z {path[k][0][2]:.3f}')
