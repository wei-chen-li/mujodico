"""trace the best automated plan on a seed: planned vs simulated wrist / fingertip core positions and object height."""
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
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd or 0)
S = Scene(load_task(nm, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=12); m = S.m
prior = np.load(os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz'))['a']
first = B['reach'].min(1); C = PL.sample_sequences(prior, first, np.random.default_rng(seed), 16)
(r_mf, sl), cand = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c), c) for c in C), key=lambda z: z[0][1] + PL.LATE_W * PL.for_sequence(B, z[1])['k_lift'])[0]; B = PL.for_sequence(B, cand)
IKs = PL.IK(S, K_); X, errs, cps, path = PL.ik_plan(S, K_, B, cand, IKs)
us, Q, tw = PL.controls(S, B, IKs, X, cand, r_mf, cps, path)
Xs = np.asarray(sim_true(S.task, us)); o = S.objects[0]; oa = o['qadr']; d = mujoco.MjData(m)
print('joints', [m.joint(j).name for j in IKs.joints][:8], '... k_lift', B['k_lift'], 'N', B['N'])
names = [m.actuator(i).name for i in range(m.nu)]; print('actuators', names[:8])
print('u_offset', np.round(getattr(S.task, 'u_offset', np.zeros(m.nu))[:6], 3), 'u_ref', np.round(np.asarray(S.task.u_ref)[:6], 3))
dtk = S.task.horizon * m.opt.timestep / B['N']
for k in range(0, S.task.horizon + 1, 15):
    kn = min(int(k * m.opt.timestep / dtk), B['N'])
    d.qpos[:] = Xs[k, :m.nq]; mujoco.mj_kinematics(m, d)
    tips = {m.geom(g).name or g: np.round(slot_core(m, d, g)[0].mean(0), 3) for g in B['slots']}
    IKs.set(X[kn], path[kn]); plan_tips = {m.geom(g).name or g: np.round(slot_core(m, IKs.d, g)[0].mean(0), 3) for g in B['slots']}
    print(f't {k * m.opt.timestep:4.2f} knot {kn:2d} | wrist joints plan {X[kn][:6]} sim {Xs[k, IKs.qadr[:6]]} | obj z {Xs[k, oa + 2]:.3f} plan {path[kn][0][2]:.3f}')
    g0 = B['slots'][0]; g3 = B['slots'][-1]
    print(f'      tip {g0} plan {plan_tips[m.geom(g0).name or g0]} sim {tips[m.geom(g0).name or g0]} | tip {g3} plan {plan_tips[m.geom(g3).name or g3]} sim {tips[m.geom(g3).name or g3]} | obj xy {Xs[k, oa:oa + 2]}')
