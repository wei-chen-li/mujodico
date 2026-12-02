"""trajectory optimization on one seed: IK-feasible sampled grasps -> TrajOpt -> honest rollout."""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, plan as PL, lp as L, refine as RF, traj_opt as TO
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task
from kin import Kin
nm, _, sd = sys.argv[1].partition(':'); seed = int(sd); ntry = int(sys.argv[2]) if len(sys.argv) > 2 else 2
S = Scene(load_task(nm, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=12); m = S.m
prior = np.load(os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz'))['a']
C = PL.sample_grasps(B, prior, np.random.default_rng(seed), 32); IKs = PL.IK(S, K_); T = S.task.horizon * m.opt.timestep; done = 0
for c in C:
    Bc = PL.for_sequence(B, c); rmf, sl = PL.mode_fixed(Bc, c); X, errs, cps, path = PL.ik_plan(S, K_, Bc, c, IKs, r_mf=rmf)
    if errs.max() > PL.IK_TOL: continue
    TOp = TO.TrajOpt(S, IKs, Bc, c, X, path, T); z0 = TOp.init()
    z, info = TOp.solve(z0, max_iter=int(os.environ.get('TO_ITER', '150')), verbose=int(os.environ.get('TO_VERB', '0')))
    Xo, patho, fo, cpo = TOp.unpack_plan(z)
    us, Xs, rinfo = PL.rollout_plan(S, Bc, IKs, Xo, c, rmf, cpo, patho, sim_true, metric, forces=fo, max_delay=0.0)
    fin = float(metric(S.task, Xs[-1])); oa = S.objects[0]['qadr']
    print(json.dumps(dict(grasp=[int(c[-1, i]) for i in range(c.shape[1])], nz=info['nz'], ncons=info['ncons'], status=info['status'], iters=info['iters'],
                          viol=info['viol'], t=round(info['t'], 1), plan_final_z=float(patho[-1][0][2]), final=fin, sim_final_z=float(Xs[-1, oa + 2]))), flush=True)
    np.savez(os.path.join(PL.RES_DIR, f'TO_{nm}_{seed}_{done}.npz'), us=us)
    done += 1
    if done >= ntry: break
