"""automatic abstract model + KSEED-style transfer on one seed, for given contact schedules (npz with 'on' (N, S)).
  python run_abs.py GripperCubeLift:40 sched_a.npz [sched_b.npz ...]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, plan as PL, abstract as AB
import xfer_tool  # noqa
import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
from simtools import sim_true, metric
from scene import Scene, load_task
from kin import Kin
import lp as L

nm, _, sd = sys.argv[1].partition(':'); seed = int(sd)
S = Scene(load_task(nm, seed)); K_ = Kin(S, 2000); m = S.m; o = S.objects[0]; T = S.task.horizon * m.opt.timestep
t = time.perf_counter(); AM = AB.AbstractModel(S, K_); t_build = time.perf_counter() - t
print('base', m.body(AM.base).name, '| joints above', [m.joint(j).name for j in AM.j_above], 'below', [m.joint(j).name for j in AM.j_below],
      '| rigid pairs', [(m.geom(AM.slots[a]).name, m.geom(AM.slots[b]).name) for a, b, _ in AM.rigid], f'| build {t_build:.1f} s', flush=True)
IKs = PL.IK(S, K_); B = L.build(S, K_, Kreg=12)
for f in sys.argv[2:]:
    z = np.load(f); on = z['on'].astype(bool); N = on.shape[0]; pts = z['pts'] if 'pts' in z.files else None; nrm = z['nrm'] if 'nrm' in z.files else None
    t = time.perf_counter(); sol = AM.solve(on, T, verbose=int(os.environ.get('ABS_VERB', '0')), pts=pts, nrm=nrm); t_nlp = time.perf_counter() - t
    path = [(sol['obj_p'][k], sol['obj_R'][k]) for k in range(N + 1)]
    # KSEED-style transfer: IK on every slot (contact slots pushed SQ_GEO into the object along the contact normal)
    x = IKs.q0[IKs.qadr].copy(); X = [x.copy()]; cps = {}; errs = []
    for k in range(1, N + 1):
        P, R = path[k]; tg = {}
        for i, g in enumerate(AM.slots):
            c = sol['cores'][k, i]
            if on[k - 1, i]:
                dv, gv = AM.f_obj(c, P, R); n = np.array(gv).ravel(); n /= np.linalg.norm(n)
                tg[g] = c - PL.SQ_GEO * n; cps[(k - 1, i)] = (R.T @ (c - AM.rad[g] * n - P), R.T @ n)
            else: tg[g] = c
        x, e = IKs.solve(x, (P, R), tg, []); X.append(x.copy()); errs.append(e)
    X = np.array(X); Bc = dict(B); Bc['k_lift'] = int(np.argmax(on.any(1))) + 1; Bc['rest'] = [False] * N
    cand = np.where(on, 0, len(B['R']))            # contact flag in plan's convention (region index unused)
    us, Xs, info = PL.rollout_plan(S, Bc, IKs, X, cand, None, cps, path, sim_true, metric, forces=sol['forces'], max_delay=0.0)
    fin = float(metric(S.task, Xs[-1])); oa = o['qadr']
    print('RESULT', json.dumps(dict(sched=os.path.basename(f), viol=sol.get('viol_by_group'), nlp=sol['status'], nlp_iters=sol['iters'], nlp_s=round(t_nlp, 1), plan_final_z=float(sol['obj_p'][-1, 2]),
                                    ik_err_max=float(max(errs)), final=fin, sim_final_z=float(Xs[-1, oa + 2]))), flush=True)
    np.savez(os.path.join(PL.RES_DIR, f'ABS_{nm}_{seed}_{os.path.basename(f)}'), us=us)
    if os.environ.get('ABS_TRACE') == '1':
        import mujoco
        d = mujoco.MjData(m); ft = np.zeros(6); dtk = T / N; Tt = np.arange(len(Xs)) * m.opt.timestep
        print('TRACE plan cube z per knot', np.round(sol['obj_p'][:, 2], 3).tolist(), flush=True)
        for k in range(0, len(Xs), 4):
            d.qpos[:] = Xs[k, :m.nq]; mujoco.mj_kinematics(m, d)
            dist = [round(1e3 * min(mujoco.mj_geomDistance(m, d, g, e, 0.1, ft) for e in o['geoms']), 1) for g in AM.slots]
            kn = min(int(Tt[k] / dtk), N); plan_c = [round(1e3 * float(np.linalg.norm(sol['cores'][kn, i] - (d.geom_xpos[g]))), 1) for i, g in enumerate(AM.slots)]
            print(f'TRACE t {Tt[k]:.2f} knot {kn:2d} cube {np.round(Xs[k, oa:oa + 3], 3).tolist()} plan cube {np.round(sol["obj_p"][kn], 3).tolist()} | pad-cube mm {dist} | pad core vs plan mm {plan_c}', flush=True)
