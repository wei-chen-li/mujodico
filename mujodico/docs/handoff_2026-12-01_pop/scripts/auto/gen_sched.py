"""schedule + warm start for the mode-fixed backbone: best sampled whole grasp that passes IK and the refinement.
  python gen_sched.py GripperCubeLift:40  -> results/auto/sched_<task>_<seed>.npz (slots, obj_geoms, tk, on) and
                                             results/auto/ws_<task>_<seed>.npz (us)"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, plan as PL, lp as L, refine as RF
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd)
S = Scene(load_task(nm, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=12); m = S.m; o = S.objects[0]
cache = os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz')
if os.path.exists(cache): prior = np.load(cache)['a']
else: r = L.solve_decomposed(B); prior = r['a']; np.savez(cache, a=prior, slack=r['slack'])
C = PL.sample_grasps(B, prior, np.random.default_rng(seed), 48); IKs = PL.IK(S, K_); best = None
for c in C:
    Bc = PL.for_sequence(B, c); rmf, sl = PL.mode_fixed(Bc, c); X, errs, cps, path = PL.ik_plan(S, K_, Bc, c, IKs, r_mf=rmf)
    if errs.max() > PL.IK_TOL: continue
    Xr, cr, fw, viol = RF.refine_plan(IKs, S, Bc, c, X, path, B['mu'] * (1 + L.MARGIN), Bc['k_lift'])
    if best is None or viol < best[0]: best = (viol, c, Bc, rmf, Xr, {**cps, **cr}, fw, path)
    if viol <= PL.REF_TOL: break
viol, c, Bc, rmf, Xr, cps, fw, path = best; N = c.shape[0]; Pn = len(B['R'])
T = S.task.horizon * m.opt.timestep; tk = np.arange(N) * T / N
us, Q, tw = PL.controls(S, Bc, IKs, Xr, c, rmf, cps, path, forces=fw)
pts = np.array([B['R'][c[-1, i]]['c_body'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
nrm = np.array([B['R'][c[-1, i]]['n'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
np.savez(os.path.join(PL.RES_DIR, f'sched_{nm}_{seed}.npz'), slots=np.array(B['slots']), obj_geoms=np.array(o['geoms']), tk=tk, on=(c < Pn).astype(float), pts=pts, nrm=nrm)
np.savez(os.path.join(PL.RES_DIR, f'ws_{nm}_{seed}.npz'), us=us)
print('SCHED', json.dumps(dict(seed=seed, viol=float(viol), grasp=[int(c[-1, i]) for i in range(c.shape[1])],
                               on=[[int(v) for v in row] for row in (c < Pn).astype(int)], slots=[m.geom(g).name for g in B['slots']])), flush=True)
