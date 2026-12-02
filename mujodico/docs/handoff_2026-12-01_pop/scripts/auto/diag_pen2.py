import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
import plan as PL, lp as L
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task
from kin import Kin
np.set_printoptions(precision=3, suppress=True, linewidth=220)
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd or 0); pick = int(sys.argv[2])
S = Scene(load_task(nm, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=12); m = S.m
prior = np.load(os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz'))['a']
C = PL.sample_sequences(prior, B['reach'].min(1), np.random.default_rng(seed), 24)
sc = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c), c) for c in C), key=lambda z: z[0][1] + PL.LATE_W * PL.for_sequence(B, z[1])['k_lift'])
(r_mf, sl), cand = sc[pick]; Bc = PL.for_sequence(B, cand); IKs = PL.IK(S, K_)
X, errs, cps, path = PL.ik_plan(S, K_, Bc, cand, IKs, r_mf=r_mf)
us, Xs, info = PL.rollout_plan(S, Bc, IKs, X, cand, r_mf, cps, path, sim_true, metric); print('rollout info', info['lift_delay'], info['arrivals'][-1:] if info['arrivals'] else None, 'final', metric(S.task, Xs[-1])); o = S.objects[0]; oa = o['qadr']; d = mujoco.MjData(m)
print('k_lift', Bc['k_lift'], 'contact points (k=lift):', {i: (np.round(1e3 * cps[(Bc['k_lift'], i)][0], 1), np.round(cps[(Bc['k_lift'], i)][1], 2)) for i in range(4) if (Bc['k_lift'], i) in cps})
print('planned contact forces at lift (fn per slot):', [round(float(r_mf['fn'][Bc['k_lift'], i].max()), 2) for i in range(4)])
og = set(o['geoms']); ft = np.zeros(6)
for k in range(0, len(Xs), 10):
    d.qpos[:] = Xs[k, :m.nq]; d.qvel[:] = Xs[k, m.nq:]; mujoco.mj_forward(m, d)
    pen = min([d.contact[c].dist for c in range(d.ncon)] or [0]); nobj = sum(1 for c in range(d.ncon) if m.geom_bodyid[d.contact[c].geom1] == o['body'] or m.geom_bodyid[d.contact[c].geom2] == o['body'])
    tipd = [round(1e3 * min(mujoco.mj_geomDistance(m, d, g, e, 0.05, ft) for e in og), 1) for g in Bc['slots']]
    print(f't {k * m.opt.timestep:4.2f} obj z {Xs[k, oa + 2]:.3f} xy {Xs[k, oa:oa + 2]} |v| {np.linalg.norm(Xs[k, m.nq + m.jnt_dofadr[m.joint(o["name"]).id]:][:3]):6.2f}  deepest contact {1e3 * pen:6.1f} mm  object contacts {nobj}  tip-object mm {tipd}')
