"""S1 dev helper: collect a seed's candidate specs exactly as auto_e2e.main (static grasp filter, nominal path, env
schedules) and pickle them; optionally solve each with IPOPT (AM.solve) to record the reference.
  python s1_dump_specs.py Task:seed [--ipopt]"""
import os, sys, time, pickle, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np


def collect_specs(S, AM, B, prior, joint, seed, ncand, ntry, way):
    import plan as PL, auto_e2e as E
    C = PL.sample_grasps(B, prior, np.random.default_rng(seed), ncand, joint=joint)
    scored = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c), c) for c in C),
                    key=lambda z: z[0][1] + PL.LATE_W * PL.for_sequence(B, z[1])['k_lift'] + PL.SPREAD_W * PL.closing_spread(B, z[1]))
    Pn = len(B['R']); seen_free = set(); out = []; nrej = 0
    for (rmf, sl), c in scored:
        if len(out) >= ntry: break
        on = c < Pn
        pts = np.array([B['R'][c[-1, i]]['c_body'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
        nrm = np.array([B['R'][c[-1, i]]['n'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
        ok_g, gp, gr, gc = AM.static_grasp(on[-1], nrm)
        if not ok_g:
            ok_g, gp, gr, gc = AM.static_grasp(on[-1], nrm, ncos=-1.0)
            if not ok_g or tuple(on[-1]) in seen_free: nrej += 1; continue
            seen_free.add(tuple(on[-1]))
        npath = E.nominal_path(S, AM, B, c, way)
        envs = E.env_schedules(S, AM, B, c, npath)
        out.append(dict(c=c, on=on, pts=pts, nrm=nrm, grasp0=(gp, gr, gc), npath=npath, envs=envs))
    return out, nrej


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('task'); ap.add_argument('--ipopt', action='store_true'); ap.add_argument('--try', dest='ntry', type=int, default=4)
    a = ap.parse_args()
    import plan as PL, lp as L, abstract as AB, objpath
    import xfer_tool  # noqa
    from scene import Scene, load_task
    from kin import Kin
    nm, _, sd = a.task.partition(':'); seed = int(sd)
    S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); B = L.build(S, K_, Kreg=12); AM = AB.AbstractModel(S, K_)
    T = S.task.horizon * S.m.opt.timestep
    way, _ = objpath.plan(S, AM); prior = np.load(os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K12.npz'))['a']
    t = time.time(); specs, nrej = collect_specs(S, AM, B, prior, L.joint_at_stage(B), seed, 256, a.ntry, way); print('specs', len(specs), 'rejected', nrej, f'{time.time() - t:.1f}s', flush=True)
    ref = []
    if a.ipopt:
        for sp in specs:
            for env in sp['envs']:
                t = time.time(); sol = AM.solve(sp['on'], T, pts=sp['pts'], nrm=sp['nrm'], env=env, grasp0=sp['grasp0'], max_iter=1000, objp0=[p for p, _ in sp['npath']])
                sol['wall'] = time.time() - t; ref.append(sol); print('IPOPT', sol['status'], sol['iters'], round(sol['wall'], 1), sol['viol_by_group'], flush=True)
    pickle.dump(dict(task=nm, seed=seed, T=T, specs=specs, ref=ref), open(os.path.join(PL.RES_DIR, 's1', f'specs_{nm}_{seed}.pkl'), 'wb'))
