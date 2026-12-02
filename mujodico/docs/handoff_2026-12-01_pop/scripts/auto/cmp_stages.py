"""Side-by-side stage comparison, automated vs hand-written cube pipeline (GripperCubeLift s40-47).

  python cmp_stages.py prior <seed>        stage 1: prior sharpness at f_ref = 4 mg/mu (current) and 1 mg/mu (the
                                           hand-written LPs' default |g|/mu); mode-fixed slack of every 'oracle' grasp
                                           (one jaw per opposing side face = the hand-written grasp type); writes the
                                           f_ref 1 prior to results/auto/cmp/F1/ and the oracle list to cmp/oracle_<s>.npz
  python cmp_stages.py run <ARM> <seed>    stage 2: plan.py's downstream (score -> IK -> refine -> controls -> rollout ->
                                           arrival + ILC) with
                                             ARM=BASE    cached f_ref 4 prior, whole-grasp sampler (= CUBE* runs)
                                             ARM=F1      f_ref 1 prior, whole-grasp sampler            (tests the prior)
                                             ARM=ORACLE  oracle opposing-face grasps, prior unused     (tests downstream)
Nothing in plan.py / lp.py is edited: functions are swapped in this process only.
"""
import os, sys, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'geo')]
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
import plan as PL, lp as L
from scene import Scene, load_task, quat_mat
from kin import Kin

TASK = 'GripperCubeLift'
CMP = os.path.join(PL.RES_DIR, 'cmp')


def _stage_f(args):
    B, k, fac = args
    from wrench_lp import wrench_lp_sa1
    reach = np.where(B['reach'] > k, 1, 0)
    return k, wrench_lp_sa1(B['patches'], [dict(start=None)] * len(B['slots']), [B['rest'][k]], B['grav'], B['mu'], 1,
                            f_ref=fac * B['mg'] / B['mu'], gamma=0.0, exclusions=B['excl'], support=B['support'], torque=True,
                            reach=reach, fmax=4 * B['mg'] / B['mu'])


def solve_f(B, fac):
    from multiprocessing import Pool
    with Pool(min(B['N'], os.cpu_count() or 4)) as pool:
        res = dict(pool.map(_stage_f, [(B, k, fac) for k in range(B['N'])]))
    return np.concatenate([res[k]['a'] for k in range(B['N'])]), np.array([float(np.sum(res[k]['slack'])) for k in range(B['N'])])


def setup(seed):
    S = Scene(load_task(TASK, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=12); m = S.m
    jaw = [int(m.geom_bodyid[g]) for g in B['slots']]; bodies = sorted(set(jaw)); jaw = [bodies.index(b) for b in jaw]
    Rw = quat_mat(S.objects[0]['start'][3:]); nw = np.array([Rw @ r['n'] for r in B['R']])
    return S, K_, B, jaw, nw


def faces(nw):
    """group regions by world normal (cube faces); keep horizontal ones."""
    F = []
    for j, n in enumerate(nw):
        for f in F:
            if nw[f[0]] @ n > 0.95: f.append(j); break
        else: F.append([j])
    return [f for f in F if abs(nw[f[0]][2]) < 0.3]


def oracle_grasps(B, jaw, nw):
    """hand-written grasp type: jaw 0 on one side face, jaw 1 on the opposite face; each pad on a region of its jaw's face
    or free, at least one pad per jaw in contact; exclusions respected; closing knot as in plan.sample_grasps."""
    N = B['N']; Pn = len(B['R']); Sn = len(B['slots']); ex = set(B['excl']) | {(b, a) for a, b in B['excl']}
    F = faces(nw); out = []
    for fa, fb in itertools.permutations(F, 2):
        if nw[fa[0]] @ nw[fb[0]] > -0.95: continue
        opts = [(fa if jaw[i] == 0 else fb) + [Pn] for i in range(Sn)]
        for asg in itertools.product(*opts):
            if any(all(asg[i] == Pn for i in range(Sn) if jaw[i] == J) for J in (0, 1)): continue
            con = [i for i in range(Sn) if asg[i] < Pn]
            if any(((i, asg[i]), (i2, asg[i2])) in ex for i in con for i2 in con if i < i2): continue
            if any(B['reach'][i, asg[i]] > N - 2 for i in con): continue
            kc = min(max(int(max(B['reach'][i, asg[i]] for i in con)), 1), N - 4)
            c = np.full((N, Sn), Pn, int)
            for i in con: c[kc:, i] = asg[i]
            out.append(c)
    return out


def prior_stats(B, a, jaw, nw):
    """held step: free mass per slot; P(opposing-face pinch) under the per-slot marginals; top region per slot."""
    k = B['N'] - 1; A = np.clip(a[k], 0, 1); Sn, Pn = A.shape
    free = np.clip(1 - A.sum(1), 0, 1)
    opp = 0.0
    for i in range(Sn):
        for i2 in range(Sn):
            if jaw[i] == 0 and jaw[i2] == 1:
                opp = max(opp, sum(A[i, j] * A[i2, j2] for j in range(Pn) for j2 in range(Pn) if nw[j] @ nw[j2] < -0.95 and abs(nw[j][2]) < 0.3))
    return dict(free=np.round(free, 2).tolist(), top=[int(np.argmax(np.r_[A[i], free[i]])) for i in range(Sn)],
                max_act=round(float(A.max()), 3), p_opp_pinch=round(opp, 3))


def is_opp(c, B, jaw, nw):
    Pn = len(B['R']); g = c[-1]; s = [[g[i] for i in range(len(g)) if jaw[i] == J and g[i] < Pn] for J in (0, 1)]
    return bool(s[0] and s[1] and all(nw[x] @ nw[y] < -0.95 and abs(nw[x][2]) < 0.3 for x in s[0] for y in s[1]))


def cmd_prior(seed):
    S, K_, B, jaw, nw = setup(seed); os.makedirs(os.path.join(CMP, 'F1'), exist_ok=True)
    z = np.load(os.path.join(PL.RES_DIR, f'lp_{TASK}_{seed}_K12.npz')); a4 = z['a']
    a1, sl1 = solve_f(B, 1.0)
    np.savez(os.path.join(CMP, 'F1', f'lp_{TASK}_{seed}_K12.npz'), a=a1, slack=sl1)
    out = dict(seed=seed, k_lift=B['k_lift'], jaw=jaw, faces=faces(nw), F4=prior_stats(B, a4, jaw, nw), F1=prior_stats(B, a1, jaw, nw))
    for nm, a in (('F4', a4), ('F1', a1)):
        C = PL.sample_grasps(B, a, np.random.default_rng(seed), 32)
        sl = [PL.mode_fixed(PL.for_sequence(B, c), c)[1] for c in C]
        out[nm].update(n_cand=len(C), frac_opp=round(np.mean([is_opp(c, B, jaw, nw) for c in C]), 2),
                       slack_min=round(min(sl), 3), n_slack0=int(sum(s < 1e-3 for s in sl)))
    O = oracle_grasps(B, jaw, nw); slo = [PL.mode_fixed(PL.for_sequence(B, c), c)[1] for c in O]
    out['ORACLE'] = dict(n=len(O), slack_min=round(min(slo), 3), n_slack0=int(sum(s < 1e-3 for s in slo)))
    np.savez(os.path.join(CMP, f'oracle_{seed}.npz'), C=np.array(O))
    print('CMP', json.dumps(out), flush=True)
    with open(os.path.join(CMP, 'prior.jsonl'), 'a') as fh: fh.write(json.dumps(out) + '\n')


H_PATCH = 0.006   # patch spacing (Scene default h)


def surface_contact_points(S, K_, B, cand, IKs, r_mf=None):
    """contact points chosen JOINTLY by the robot: at the held knot, IK with each contact slot's core free to sit anywhere on
    its region's surface (normal offset rad - SQ_GEO from the nearest member patch, tangential distance to it <= h/2), plus
    the same free-slot clearance / environment terms as plan.IK.solve. The achieved body-frame points replace plan's
    per-region independent choice for every knot the slot holds that region."""
    from scipy.optimize import least_squares
    from kin import slot_core
    from scene import sdf_world
    m, d = IKs.m, IKs.d; o = S.objects[0]; P = o['patches']; Pn = len(B['R']); N = B['N']; og = o['geoms']
    Bc = PL.for_sequence(B, cand); path = PL.object_path(S, Bc); k = N - 1; pos, R = path[k + 1]
    con = {i: int(cand[k, i]) for i in range(cand.shape[1]) if cand[k, i] < Pn}
    free = [g for i, g in enumerate(B['slots']) if i not in con]
    def near(i, q):
        mem = B['R'][con[i]]['members']; pm = P['p'][mem]; nm = P['n'][mem]; a = int(np.argmin(np.linalg.norm(pm - q, axis=1)))
        return pm[a], nm[a]
    def res(x):
        IKs.set(x, (pos, R)); out = []
        for i, j in con.items():
            g = B['slots'][i]; c, r = slot_core(m, d, g, 1); q = R.T @ (c[0] - pos); pm, nm = near(i, q); v = q - pm
            out += [30 * (nm @ v - (IKs.rad[g] - PL.SQ_GEO)), 30 * max(0.0, np.linalg.norm(v - nm * (nm @ v)) - H_PATCH / 2)]
        for g in free:
            c, r = slot_core(m, d, g, 5)
            for p in c: out.append(300 * max(0.0, r + PL.CLEAR - min(sdf_world(m, d, e, p) for e in og)))
        for g, e in IKs.env_pairs:
            c, r = slot_core(m, d, g, 3)
            for p in c: out.append(1000 * max(0.0, r - sdf_world(m, d, e, p)))
        return np.r_[out, 0.003 * (x - IKs.mid) / IKs.rng]
    lo = np.where(np.isfinite(IKs.lo), IKs.lo, -np.inf); hi = np.where(np.isfinite(IKs.hi), IKs.hi, np.inf)
    # start: plan's own grasp-knot IK (independent targets) -> then slide on the surfaces
    base = PL._orig_contact_points(B, cand, S, None, r_mf=r_mf)
    tg = {B['slots'][i]: pos + R @ (base[(k, i)][0] + (IKs.rad[B['slots'][i]] - PL.SQ_GEO) * base[(k, i)][1]) for i in con}
    x0, _ = IKs.solve(IKs.q0[IKs.qadr].copy(), (pos, R), tg, free)
    sol = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=400, xtol=1e-10, ftol=1e-12)
    IKs.set(sol.x, (pos, R)); out = {}
    for i, j in con.items():
        g = B['slots'][i]; c, _ = slot_core(m, d, g, 1); q = R.T @ (c[0] - pos); pm, nm = near(i, q); pt = q - nm * (nm @ (q - pm))
        for kk in range(N):
            if cand[kk, i] == j: out[(kk, i)] = (pt, nm)
    return out


def enable_surface_points(S, K_, IKs_holder):
    PL._orig_contact_points = PL.contact_points
    def cp(B, cand, S_, rad, obj=0, r_mf=None):
        if 'IKs' not in IKs_holder: IKs_holder['IKs'] = PL.IK(S, K_)
        return surface_contact_points(S, K_, B, cand, IKs_holder['IKs'], r_mf=r_mf)
    PL.contact_points = cp


def cmd_run(arm, seed):
    os.environ['AUTO_JOINT'] = '0'; os.environ['AUTO_SAMPLER'] = 'grasp'
    d = os.path.join(CMP, arm); os.makedirs(d, exist_ok=True)
    if arm.endswith('_S'):   # surface contact points: needs Scene / Kin of the same seed (plan.main builds its own; same seed -> same)
        S = Scene(load_task(TASK, seed)); K_ = Kin(S, 3000); enable_surface_points(S, K_, {})
        arm = arm[:-2]
    arm = arm.split('_')[0]   # ORACLE_NP -> ORACLE (suffixes only name the run)
    if arm == 'BASE':
        import shutil; shutil.copy(os.path.join(PL.RES_DIR, f'lp_{TASK}_{seed}_K12.npz'), d)
    elif arm == 'F1':   # prior written by cmd_prior
        import shutil
        if d != os.path.join(CMP, 'F1'): shutil.copy(os.path.join(CMP, 'F1', f'lp_{TASK}_{seed}_K12.npz'), d)
    elif arm == 'ORACLE':
        import shutil; shutil.copy(os.path.join(PL.RES_DIR, f'lp_{TASK}_{seed}_K12.npz'), d)
        O = list(np.load(os.path.join(CMP, f'oracle_{seed}.npz'))['C'])
        PL.sample_grasps = lambda B, prior, rng, K=32, **kw: O
    PL.RES_DIR = d
    sys.argv = ['plan.py', f'{TASK}:{seed}', '--cand', '32', '--top', '4', '--label', os.path.basename(d)]
    PL.main()


if __name__ == '__main__':
    if sys.argv[1] == 'prior': cmd_prior(int(sys.argv[2]))
    else: cmd_run(sys.argv[2], int(sys.argv[3]))
