"""S4 diagnostic: abstract.py (single body) vs abstract_multi (S4_NOTARGET) plan of the same candidate: robot force norms and
slot cores in the tool frame per knot. usage: s4_cmp_ref.py Task:seed SOL_multi.pkl"""
import os, sys, pickle; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan as PL, lp as L, abstract as AB, auto_e2e as E2E
import xfer_tool  # noqa
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd or 0); S = Scene(load_task(nm, seed)); S.seed = seed
K_ = Kin(S, 2000); B = L.build(S, K_); AM = AB.AbstractModel(S, K_); T = S.task.horizon * S.m.opt.timestep
import objpath; way, _ = objpath.plan(S, AM)
prior = np.load(os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz'))['a']; joint = L.joint_at_stage(B)
C = PL.sample_grasps(B, prior, np.random.default_rng(seed), 256, joint=joint)
scored = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c), c) for c in C), key=lambda z: z[0][1] + PL.LATE_W * PL.for_sequence(B, z[1])['k_lift'] + PL.SPREAD_W * PL.closing_spread(B, z[1]))
c = scored[0][1]; Pn = len(B['R']); on = c < Pn
pts = np.array([B['R'][c[-1, i]]['c_body'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
nrm = np.array([B['R'][c[-1, i]]['n'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
ok_g, gp, gr, gc = AM.static_grasp(on[-1], nrm); print('grasp', c[-1], ok_g)
npath = E2E.nominal_path(S, AM, B, c, way); env = E2E.env_schedules(S, AM, B, c, npath)[0]
sol = AM.solve(on, T, pts=pts, nrm=nrm, env=env, grasp0=(gp, gr, gc), max_iter=1000, objp0=[p_ for p_, _ in npath]); print('REF', sol['status'])
z = pickle.load(open(sys.argv[2], 'rb')); sm = z['sol']
for name, s_ in (('REF', sol), ('MULTI', sm)):
    print('=====', name)
    for k in range(1, len(s_['obj_p'])):
        R = s_['obj_R'][k]; P = s_['obj_p'][k]
        fs = [round(float(np.linalg.norm(s_['forces'].get((k - 1, i), np.zeros(3)))), 3) for i in range(on.shape[1])]
        cs = [np.round(1e3 * (R.T @ (s_['cores'][k, i] - P))).astype(int).tolist() for i in range(on.shape[1])]
        print(k, 'obj', np.round(1e3 * P).astype(int).tolist(), '|f|', fs, 'cores(tool frame mm)', cs)
