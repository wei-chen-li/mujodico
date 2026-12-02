"""S4 driver: the end-to-end automated pipeline with the multi-body abstract model (abstract_multi.MultiModel).
Same stages as auto_e2e.py (scene, kinematics, LP prior over the tool, whole-grasp sampler, static grasp check, KSEED
transfer via auto_e2e.transfer), with step 6 replaced by the multi-body model:
  * target bodies (cost-weighted passive bodies the robot cannot touch) get nominal coordinate paths start -> goal;
  * body-body schedules from the nominal paths' geometry: a target moves only while a body-body contact that can move it
    is on (its motion window); targets whose starts are farther apart than the pushing geom's extent cannot be pushed at
    once -> sequential windows, nearest-neighbour order (from the tool's start); closer ones share a window;
  * environment schedules: the tool's from its nominal path (auto_e2e.env_schedules rule: on where the gap is closed),
    a target's 'free' (relaxed complementarity) from its window on, stick before;
  * the tool's path is free: initial guess = rest, then per work knot the tool pose that puts the scheduled body-body
    contacts on their targets (pushing along the target's motion), base rigidly attached to the tool through the grasp;
  * interleaving (step 7): re-derive the schedules from the solved paths and re-solve (AUTO_INTERLEAVE rounds), every
    round transferred, best rollout kept.
  python auto_e2e_multi.py <Task:seed> [--label S4_X] [--cand 256] [--try 4] [--top 2]
"""
import os, sys, json, time, argparse, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import plan as PL, lp as L, abstract as AB
import auto_e2e as E2E
import abstract_multi as AMU
import xfer_tool  # noqa: F401
from scene import Scene, load_task
from kin import Kin

WORK_LEAD = (2, 4)     # lead (knots, lift -> first work window): at least [0]; variants = speed-limit estimate and estimate + [1] - [0]
PUSH_COS = 0.7         # initial guess: pushing contact normal within acos(0.7) of the target's motion direction
LIM_TOL = 1e-4         # a slide coordinate this close to its bound on the nominal path -> joint-limit contact on
if os.environ.get('S4_VBASE'): AB.V_BASE = float(os.environ['S4_VBASE'])   # base speed limit override (setting under test)
UPS = int(os.environ.get('S4_UPS', '2'))   # transfer IK sub-knots per abstract knot (setting)
WC_PASSES = int(os.environ.get('S4_WC', '0'))   # guarded work-point correction passes (tested, rejected on T10: default off)
PUSH = float(os.environ.get('S4_PUSH', '0'))    # work-contact push-through depth (m) in the transfer (tested, rejected: off)
WC_MAX = 0.05                                   # largest work-point shift (m), as auto_e2e.FPOS_MAX
HOVER = float(os.environ.get('S4_HOVER', str(PL.HOVER)))   # transfer: the sub-knot before a first contact hovers PL.HOVER out along the normal
END_FREE = 1           # knots at the end left for the tool's own goal (no work window)


def target_paths(MM, N, windows):
    """nominal coordinate paths: every target rests until its window, moves linearly over it, then rests at its goal."""
    out = []
    for bi, B_ in enumerate(MM.bodies):
        if bi == 0: out.append(None); continue
        if B_['kind'] == 'free':
            x0 = np.r_[B_['P0'], 0, 0, 0]; rg = (Rotation.from_quat(np.roll(B_['goal'][3:], -1)) * Rotation.from_matrix(B_['R0']).inv()).as_rotvec()
            xg = np.r_[B_['goal'][:3], rg] if B_['target'] else x0
        else:
            x0 = B_['qs'].copy(); xg = B_['goal'].copy() if B_['target'] else x0
            for j, lim in enumerate(B_['lim']):
                if lim is not None: xg[j] = np.clip(xg[j], lim[0], lim[1])
        w = windows.get(bi)
        P = []
        for k in range(N + 1):
            s = 0.0 if w is None else float(np.clip((k - w[0]) / max(w[1] + 1 - w[0], 1), 0, 1))   # on-index w[0] -> knot w[0]+1
            x = (1 - s) * x0 + s * xg
            if B_['kind'] == 'free' and 0 < s < 1:   # orientation by slerp; height = lowest at which the body rests on the
                x[3:] = (Rotation.from_rotvec(s * xg[3:]) if True else None).as_rotvec()   # environment (rolls / pivots over it)
                P_, R_ = MM.pose_np(bi, x); ec_ = [ec for ec in MM.envc if ec['bi'] == bi]
                if ec_:
                    gmin = min(float(ec['f'](P_ + R_ @ ec['p'])[0]) - ec['r'] for ec in ec_)
                    x[2] -= gmin   # sdf of a horizontal support plane: shifting z by -gmin closes the smallest gap
            P.append(x)
        out.append(np.array(P))
    return out


def windows_for(MM, kl, lead):
    """work windows (on-indices, inclusive) per target body: groups of targets one pushing geom can reach at once, in
    nearest-neighbour order from the tool's start, splitting [kl + lead, N - 1 - END_FREE]."""
    m = MM.m; N = MM._N; tg = [bi for bi, B_ in enumerate(MM.bodies) if B_['target']]
    pushers = {bi: [c for c in range(len(MM.bbc)) if {MM.bbc[c]['a'], MM.bbc[c]['b']} == {0, bi}] for bi in tg}
    tg = [bi for bi in tg if pushers[bi]]
    if not tg or os.environ.get('S4_NOTARGET') == '1': return {}, pushers   # (diagnostic: tool-only plan)
    ext = max(2 * float(m.geom_rbound[MM.bbc[c]['gp'] if MM.bbc[c]['a'] == 0 else MM.bbc[c]['g']]) for bi in tg for c in pushers[bi])
    pos = {bi: MM.bodies[bi]['P0'] + MM.bodies[bi]['R0'] @ MM.bodies[bi]['com'] for bi in tg}
    groups = []
    for bi in tg:
        g = next((g for g in groups if all(np.linalg.norm(pos[bi] - pos[b2]) <= ext for b2 in g)), None)
        (g.append(bi) if g is not None else groups.append([bi]))
    cur = MM.bodies[0]['P0']; order = []
    while groups:
        j = int(np.argmin([min(np.linalg.norm(pos[b] - cur) for b in g) for g in groups])); g = groups.pop(j); order.append(g)
        cur = np.mean([pos[b] for b in g], 0)
    k0, k1 = min(kl + lead, N - 1 - END_FREE), N - 1 - END_FREE; n = len(order); edges = np.linspace(k0, k1 + 1, n + 1)
    win = {}
    for gi, g in enumerate(order):
        a = int(round(edges[gi])); b = max(a, int(round(edges[gi + 1])) - 1)
        for bi in g: win[bi] = (min(a, k1), min(b, k1))
    return win, pushers


def schedules(MM, on, kl, tool_path, tpaths, win, pushers):
    """mode arrays (N, n_env), (N, n_bb). tool_path: (N+1) (P, R); tpaths: coordinate paths of the other bodies."""
    N = on.shape[0]; env = np.zeros((N, len(MM.envc)), int); bb = np.zeros((N, len(MM.bbc)), int)
    def pose(bi, k):
        return tool_path[k] if bi == 0 else MM.pose_np(bi, tpaths[bi][k])
    for c, ec in enumerate(MM.envc):
        bi = ec['bi']
        for k in range(N):
            P, R = pose(bi, k + 1); P0, R0 = pose(bi, k)
            gap = float(ec['f'](P + R @ ec['p'])[0]) - ec['r']; disp = np.linalg.norm((P + R @ ec['p']) - (P0 + R0 @ ec['p']))
            if MM.bodies[bi]['target'] and bi in win and k >= win[bi][0]: env[k, c] = 3
            elif gap <= E2E.GAP_ON: env[k, c] = 2 if disp > E2E.SLIDE_MIN else 1
    env0 = np.array([1 if float(ec['f'](pose(ec['bi'], 0)[0] + pose(ec['bi'], 0)[1] @ ec['p'])[0]) - ec['r'] <= E2E.GAP_ON else 0 for ec in MM.envc], int)
    bb0 = np.array([1 if _bb_gap(MM, c, pose(bc['a'], 0), pose(bc['b'], 0)) <= E2E.GAP_ON else 0 for c, bc in enumerate(MM.bbc)], int)
    lim = np.zeros((N, len(MM.limc)), int)
    for c, (bi, j, sd_) in enumerate(MM.limc):
        bound = MM.bodies[bi]['lim'][j][0 if sd_ < 0 else 1]
        for k in range(N): lim[k, c] = int(abs(tpaths[bi][k + 1][j] - bound) <= LIM_TOL)
    for bi, (a, b) in win.items():
        cs = pushers[bi]
        # one pushing candidate per target: the one closest to contact at the start
        c = min(cs, key=lambda c: abs(_bb_gap(MM, c, pose(MM.bbc[c]['a'], 0), pose(MM.bbc[c]['b'], 0))))
        bb[a:b + 1, c] = 2
    return dict(env=env, bb=bb, env0=env0, bb0=bb0, lim=lim)


def _bb_gap(MM, c, pa, pb):
    bc = MM.bbc[c]; x = pa[0] + pa[1] @ bc['p']
    return float(MM.f_geom(bc['g'])(x, pb[0], pb[1])[0]) - bc['r']


def _dir_target(MM, bi, tp, k):
    """unit world displacement of target bi's centre of mass over its next knot of the nominal path (0 if none)."""
    a = MM.pose_np(bi, tp[bi][k]); b = MM.pose_np(bi, tp[bi][min(k + 1, len(tp[bi]) - 1)])
    com = MM.bodies[bi]['com']; d = (b[0] + b[1] @ com) - (a[0] + a[1] @ com); n = np.linalg.norm(d)
    return d / n if n > 1e-9 else np.zeros(3)


def tool_guess(MM, on, kl, tool_path, tpaths, bb, grasp0):
    """initial guess: tool rests until its lift, then per work knot the tool pose putting the scheduled contacts on their
    targets (pushing along the targets' motion), interpolated between; base rigid with the tool through the grasp."""
    N, Sn = on.shape; tool = MM.bodies[0]; R0t = tool['R0']; P0t = tool['P0']
    X = np.zeros((N + 1, 6)); X[:, :3] = P0t; work = {}
    prev = np.r_[P0t, 0, 0, 0]
    for k in range(1, N + 1):
        act = [c for c in range(len(MM.bbc)) if bb[k - 1, c]]
        if not act: continue
        def res(x):
            Pt, Rt = x[:3], Rotation.from_rotvec(x[3:]).as_matrix() @ R0t; out = []
            for c in act:
                bc = MM.bbc[c]; a, b = bc['a'], bc['b']
                pa = (Pt, Rt) if a == 0 else MM.pose_np(a, tpaths[a][k]); pb = (Pt, Rt) if b == 0 else MM.pose_np(b, tpaths[b][k])
                xw = pa[0] + pa[1] @ bc['p']; dv, gv = MM.f_geom(bc['g'])(xw, pb[0], pb[1]); n = np.array(gv).ravel(); n /= max(np.linalg.norm(n), 1e-9)
                tgt = a if a != 0 else b; dirt = _dir_target(MM, tgt, tpaths, k - 1); push = n if a == tgt else -n
                out += [30 * (float(dv) - bc['r']), 0.3 * max(0.0, PUSH_COS - float(push @ dirt)) if dirt.any() else 0.0]
            for ec in MM.envc:
                if ec['bi'] == 0: out.append(30 * max(0.0, 0.005 - float(ec['f'](Pt + Rt @ ec['p'])[0])))
            return np.r_[out, 0.2 * (x[:3] - prev[:3]), 0.02 * (x[3:] - prev[3:])]
        best = None
        for x0 in (prev, prev + np.r_[0, 0, 0.05, 0, 0, 0]):
            r_ = least_squares(res, x0, max_nfev=400)
            if best is None or r_.cost < best.cost: best = r_
        X[k] = best.x; prev = best.x; work[k] = best.cost
    ks = sorted(work)
    w = MM.bodies[0]['w']; g = MM.bodies[0]['goal']
    for k in range(N + 1):   # interpolate between rest (<= kl), work knots, and the end (last work pose + weighted goal rows)
        if k in work: continue
        if k <= kl or not ks: X[k] = np.r_[P0t, 0, 0, 0] if (k <= kl or not ks) else X[k]; continue
        nxt = [kk for kk in ks if kk > k]; prv = [kk for kk in ks if kk < k]
        if nxt and prv: a, b = prv[-1], nxt[0]; s = (k - a) / (b - a); X[k] = (1 - s) * X[a] + s * X[b]
        elif nxt: a, b = kl, nxt[0]; s = (k - a) / (b - a); X[k] = (1 - s) * np.r_[P0t, 0, 0, 0] + s * X[b]
        else:
            xe = X[prv[-1]].copy()
            for j in range(3):
                if w[j] > 0: xe[j] = g[j]
            s = (k - prv[-1]) / max(N - prv[-1], 1); X[k] = (1 - s) * X[prv[-1]] + s * xe
    if not ks:   # no work: the tool follows its own nominal path
        for k in range(N + 1):
            X[k, :3] = tool_path[k][0]; X[k, 3:] = (Rotation.from_matrix(tool_path[k][1]) * Rotation.from_matrix(R0t).inv()).as_rotvec()
    # base: rest -> grasp (until the first contact knot), then rigid with the tool
    gp, gr, gc = grasp0; Rg = Rotation.from_rotvec(gr).as_matrix() @ MM.B0R
    k1 = int(np.argmax(on.any(1))) + 1; base, cores = [], np.zeros((N + 1, Sn, 3))
    for k in range(N + 1):
        Rt = Rotation.from_rotvec(X[k, 3:]).as_matrix() @ R0t; Pt = X[k, :3]
        if k >= k1:
            Rb = Rt @ R0t.T @ Rg; pb = Pt + Rt @ R0t.T @ (gp - P0t)
            base.append((pb, (Rotation.from_matrix(Rb) * Rotation.from_matrix(MM.B0R).inv()).as_rotvec())); cores[k] = gc
        else:
            a_ = k / max(k1, 1); base.append(((1 - a_) * MM.B0p + a_ * gp, a_ * gr))
            for i, g_ in enumerate(MM.slots): cores[k, i] = (1 - a_) * MM.c0[g_] + a_ * gc[i]
    return X, base, cores, work


def refine(sol, on, B, fac, MM=None):
    """transfer on a finer knot grid: every knot interval split into fac (base pose and base-frame slot cores interpolated,
    tool pose interpolated; a slot is in contact at a sub-knot only if it is in contact at both ends of the interval), so the
    whole-robot IK follows the planned Cartesian motion between knots instead of a joint-space interpolation."""
    from scipy.spatial.transform import Slerp
    if fac <= 1: return sol, on, B
    N, Sn = on.shape; N2 = N * fac; on2 = np.zeros((N2, Sn), bool); forces = {}
    for j in range(N2):
        k = j // fac; last = (j % fac) == fac - 1
        on2[j] = on[k] if last else (on[k] & (on[k - 1] if k >= 1 else False))
        for i in range(Sn):
            if on2[j, i] and (k, i) in sol['forces']: forces[(j, i)] = sol['forces'][(k, i)]
    cores, op, oR = [], [], []
    for k in range(N):
        sb = Slerp([0, 1], Rotation.from_matrix(np.stack([sol['base_R'][k], sol['base_R'][k + 1]])))
        so = Slerp([0, 1], Rotation.from_matrix(np.stack([sol['obj_R'][k], sol['obj_R'][k + 1]])))
        for q in range(fac):
            s = q / fac; Rb = sb([s]).as_matrix()[0]; pb = (1 - s) * sol['base_p'][k] + s * sol['base_p'][k + 1]
            cq = pb + ((1 - s) * sol['cores_base'][k] + s * sol['cores_base'][k + 1]) @ Rb.T
            if HOVER > 0 and MM is not None and q > 0:   # first contact in this interval: approach along the contact normal
                for i in range(Sn):
                    if on[k, i] and not (on[k - 1, i] if k >= 1 else False):
                        c1 = sol['cores'][k + 1, i]; n = np.array(MM.f_obj(c1, sol['obj_p'][k + 1], sol['obj_R'][k + 1])[1]).ravel()
                        cq[i] = c1 + HOVER * n / max(np.linalg.norm(n), 1e-9)
            cores.append(cq)
            op.append((1 - s) * sol['obj_p'][k] + s * sol['obj_p'][k + 1]); oR.append(so([s]).as_matrix()[0])
    cores.append(sol['cores'][N]); op.append(sol['obj_p'][N]); oR.append(sol['obj_R'][N])
    sol2 = dict(sol, cores=np.array(cores), obj_p=np.array(op), obj_R=np.array(oR), forces=forces)
    return sol2, on2, dict(B, N=N2)


def transfer_wc(S, MM, IKs, B, on, sol, bb, sim_true, metric):
    """auto_e2e.transfer on the refined grid, then a guarded WORK-POINT correction (the tool-use analogue of auto_e2e's
    final-position correction): roll out, measure at every work knot (a body-body contact scheduled on) the tool's working
    geom (the tool side of that contact) against the plan, shift the planned motion (tool, base, slot cores) by the error
    (interpolated between work knots, ramped from the lift), redo IK + transfer; keep only if the judge's metric improves."""
    m = S.m; N = on.shape[0]; H = S.task.horizon; tool = MM.bodies[0]; qa = tool['qadr']
    Sp = copy.copy(S); Sp.objects = [dict(o) for o in S.objects]; g7 = np.array(Sp.objects[0]['goal'], float)
    g7[:3] = sol['obj_p'][-1]; Sp.objects[0]['goal'] = g7     # final-position correction aims at the planned tool pose
    def run(sl):
        sf, onf, Bf = refine(sl, on, B, UPS, MM); return E2E.transfer(Sp, MM, IKs, Bf, onf, sf, sim_true, metric)
    if PUSH > 0 and sol.get('f_bb'):   # work contacts aimed PUSH beyond the planned contact along the push (cf. SQ_GEO for slots)
        d = np.zeros((N + 1, 3))
        for (kk, c), fb in sol['f_bb'].items():
            nf = np.linalg.norm(fb)
            if nf < 1e-9: continue
            tgt_is_a = MM.bbc[c]['a'] != 0; d[kk + 1] += PUSH * (fb / nf if tgt_is_a else -fb / nf)
        sol = dict(sol, obj_p=sol['obj_p'] + d, cores=sol['cores'] + d[:, None], base_p=sol['base_p'] + d)
    us, res = run(sol); res['wc'] = 0
    work = [k for k in range(1, N + 1) if bb[k - 1].any()]
    if not work or WC_PASSES <= 0 or res['ok']: return us, res
    pts = {}
    for k in work:
        c = int(np.nonzero(bb[k - 1])[0][0]); bc = MM.bbc[c]
        pts[k] = np.array(bc['p']) if bc['a'] == 0 else np.array(m.geom_pos[bc['g']], float)   # tool frame
    k_on = int(np.argmax(on.any(1))) + 1; corr = np.zeros((N + 1, 3)); best = (us, res)
    for p in range(WC_PASSES):
        X = np.asarray(sim_true(S.task, best[0])); e = {}
        for k in work:
            t = min(int(round(k * H / N)), len(X) - 1); Pa = X[t, qa:qa + 3]; Ra = Rotation.from_quat(np.roll(X[t, qa + 3:qa + 7], -1)).as_matrix()
            e[k] = (sol['obj_p'][k] + sol['obj_R'][k] @ pts[k]) - (Pa + Ra @ pts[k])
        ks = sorted(e); E = np.array([e[k] for k in ks]); d = np.zeros((N + 1, 3))
        for j in range(3): d[:, j] = np.interp(np.arange(N + 1), [k_on] + ks, [0.0] + list(E[:, j]))
        d[:k_on] = 0.0
        if np.linalg.norm(d, axis=1).max() > WC_MAX: d *= WC_MAX / np.linalg.norm(d, axis=1).max()
        c2 = corr + d; sl = dict(sol, obj_p=sol['obj_p'] + c2, cores=sol['cores'] + c2[:, None], base_p=sol['base_p'] + c2)
        us2, res2 = run(sl)
        print(f'WORK-POINT correction pass {p + 1}: max |e| {1e3 * max(np.linalg.norm(v) for v in e.values()):.1f} mm, final {best[1]["final"]:.4f} -> {res2["final"]:.4f}', flush=True)
        if not res2['final'] < best[1]['final']: break
        corr = c2; res2['wc'] = p + 1; best = (us2, res2)
        if res2['ok']: break
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('task'); ap.add_argument('--label', default='S4'); ap.add_argument('--cand', type=int, default=256)
    ap.add_argument('--try', dest='ntry', type=int, default=4); ap.add_argument('--top', type=int, default=2); ap.add_argument('--K', type=int, default=12)
    ap.add_argument('--no-transfer', action='store_true')
    a = ap.parse_args()
    import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
    from simtools import sim_true, metric
    nm, _, sd = a.task.partition(':'); seed = int(sd or 0); t0 = time.time()
    S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); B = L.build(S, K_, Kreg=a.K)
    MM = AMU.MultiModel(S, K_); IKs = PL.IK(S, K_); print(MM.describe(), flush=True)
    m = S.m; T = S.task.horizon * m.opt.timestep; N = B['N']; MM._N = N
    print('rest metric', float(metric(S.task, np.asarray(S.task.x_0))), flush=True)
    import objpath; way, way_info = objpath.plan(S, MM); print('tool object path:', way_info, flush=True)
    cache = os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K{a.K}.npz'); t1 = time.time()
    if os.path.exists(cache): prior = np.load(cache)['a']
    else:
        r = None
        try:
            import lp_ipm; r = lp_ipm.solve_decomposed_ipm(B); r = r if r.get('status') == 'ok' else None
        except Exception as e: print('LP: IPM failed, HiGHS fallback:', repr(e)[:100], flush=True)
        if r is None: r = L.solve_decomposed(B)
        prior = r['a']; np.savez(cache, a=prior, slack=r['slack'])
    t_lp = time.time() - t1; joint = L.joint_at_stage(B)
    C = PL.sample_grasps(B, prior, np.random.default_rng(seed), a.cand, joint=joint)
    scored = sorted(((PL.mode_fixed(PL.for_sequence(B, c), c), c) for c in C),
                    key=lambda z: z[0][1] + PL.LATE_W * PL.for_sequence(B, z[1])['k_lift'] + PL.SPREAD_W * PL.closing_spread(B, z[1]))
    rows = []; best = None; Pn = len(B['R']); ntried = 0; nrej = 0; seen_free = set()
    for (rmf, sl), c in scored:
        if ntried >= a.ntry or sum(1 for r_ in rows if r_.get('nlp_ok') and not r_.get('round')) >= a.top: break
        on = c < Pn
        nrm = np.array([B['R'][c[-1, i]]['n'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
        ok_g, gp, gr, gc = MM.static_grasp(on[-1], nrm)
        if not ok_g:
            ok_g, gp, gr, gc = MM.static_grasp(on[-1], nrm, ncos=-1.0)
            if not ok_g or tuple(on[-1]) in seen_free: nrej += 1; continue
            seen_free.add(tuple(on[-1]))
        ntried += 1; npath = E2E.nominal_path(S, MM, B, c, way); kl = PL.for_sequence(B, c)['k_lift']
        # lead time from the tool's lift to its first work pose, from the speed limits (rotation is carried by the base
        # under the rigid grasp): probe with the shortest lead, measure the first work pose of the tool guess
        win, pushers = windows_for(MM, kl, WORK_LEAD[0]); tp = target_paths(MM, N, win)
        Xp, _, _, wp = tool_guess(MM, on, kl, npath, tp, schedules(MM, on, kl, npath, tp, win, pushers)['bb'], (gp, gr, gc))
        if wp:
            kw = min(wp); h_ = T / N
            need = int(np.ceil(max(np.linalg.norm(Xp[kw, 3:]) / (AB.V_BROT * h_), np.linalg.norm(Xp[kw, :3] - MM.bodies[0]['P0']) / (min(AB.V_OBJ, AB.V_BASE) * h_)))) + 1
        else: need = WORK_LEAD[0]
        ng = len({w for w in win.values()}); cap = max(1, N - 1 - END_FREE - (ng - 1) - kl)
        leads = sorted({min(max(need, WORK_LEAD[0]), cap), min(max(need, WORK_LEAD[0]) + WORK_LEAD[1] - WORK_LEAD[0], cap)})
        print(f"cand {ntried}: lead estimate {need} (first work knot {min(wp) if wp else None}) -> leads {leads}", flush=True)
        for lead in leads:
            win, pushers = windows_for(MM, kl, lead); tp = target_paths(MM, N, win)
            sch = schedules(MM, on, kl, npath, tp, win, pushers)
            Xt, base, cores, work = tool_guess(MM, on, kl, npath, tp, sch['bb'], (gp, gr, gc))
            init = dict(paths=[Xt] + tp[1:], base=base, cores=cores)
            print(f'cand {ntried} lead {lead}: kl {kl}, windows {win}, tool-guess residual cost ' + str({k: round(v, 4) for k, v in work.items()}), flush=True)
            sols = []; t2 = time.time()
            sol = MM.solve_multi(on, T, sch, (gp, gr, gc), init, max_iter=E2E.NLP_ITERS)
            vmax = max(sol.get('viol_by_group', {0: 0}).values()); sols.append((sol, vmax, sch, None, 0, time.time() - t2))
            for rnd in range(1, E2E.INTERLEAVE + 1):   # step 7: solved paths -> schedules re-derived, re-solved warm
                ps = sols[-1][0]
                if not (ps['status'] == 'Solve_Succeeded' or sols[-1][1] < E2E.ACCEPT_VIOL): break
                tp2 = [None] + [ps['X'][bi] for bi in range(1, len(MM.bodies))]
                sch2 = schedules(MM, on, kl, [(ps['obj_p'][k], ps['obj_R'][k]) for k in range(N + 1)], tp2, win, pushers)
                if all((sch2[k_] == sols[-1][2][k_]).all() for k_ in sch2): break
                init2 = dict(paths=ps['X'], base=[(ps['base_p'][k], ps['base_rv'][k]) for k in range(N + 1)], cores=ps['cores_base'])
                t2 = time.time(); s2 = MM.solve_multi(on, T, sch2, (gp, gr, gc), init2, max_iter=E2E.NLP_ITERS)
                sols.append((s2, max(s2.get('viol_by_group', {0: 0}).values()), sch2, None, rnd, time.time() - t2))
            for sol, vmax, sch_, bb_, rnd, dt_ in sols:
                nlp_ok = sol['status'] == 'Solve_Succeeded' or vmax < E2E.ACCEPT_VIOL
                xf = np.array(S.task.x_goal, float).copy(); xpl = np.array(S.task.x_0, float).copy()
                for bi, B_ in enumerate(MM.bodies):   # planned final state of the passive bodies -> plan's own metric
                    P, R = sol['poses'][bi][-1]
                    if B_['kind'] == 'free': xpl[B_['qadr']:B_['qadr'] + 3] = P; xpl[B_['qadr'] + 3:B_['qadr'] + 7] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
                    else:
                        for j, qa in enumerate(B_['qa']): xpl[qa] = sol['X'][bi][-1, j]
                row = dict(label=a.label, task=nm, seed=seed, grasp=[int(v) for v in c[-1]], lead=lead, round=rnd, windows={MM.bodies[b]['name']: w for b, w in win.items()},
                           viol_groups={k_: v_ for k_, v_ in sol.get('viol_by_group', {}).items() if v_ > 1e-3}, viol_knots=sol.get('viol_knots'), pivot=bool(getattr(MM, 'last_pivot', None) is not None), nlp=sol['status'], nlp_iters=sol['iters'],
                           nlp_s=round(dt_, 1), nlp_viol=vmax, nlp_ok=bool(nlp_ok), plan_metric=float(metric(S.task, xpl)),
                           base_rot_max=float(np.linalg.norm(sol['base_rv'], axis=1).max()),
                           f_bb={MM.bbc[c_]['name'] + f'@{k_}': round(float(np.linalg.norm(v)), 4) for (k_, c_), v in sorted(sol['f_bb'].items())})
                if nlp_ok and not a.no_transfer:
                    us, res = transfer_wc(S, MM, IKs, B, on, sol, sch_['bb'], sim_true, metric); row.update(res); row['ups'] = UPS
                    row['key'] = (max(res['final'], res.get('final_fine', res['final'])) if res['ok'] else 10 + res['final'])
                    if not np.isfinite(row['key']): row['key'] = np.inf   # a blown-up rollout never wins the selection
                    if best is None or row['key'] < best[0]['key']: best = (row, us)
                    if os.environ.get('S4_DUMP'): np.savez(os.path.join(os.environ['S4_DUMP'], f'US_{a.label}_{nm}_{seed}_c{ntried}_l{lead}_r{rnd}.npz'), us=us)
                rows.append(row); print('ROW', json.dumps(row, default=float), flush=True)
                if os.environ.get('S4_DUMP'):
                    import pickle
                    with open(os.path.join(os.environ['S4_DUMP'], f'SOL_{a.label}_{nm}_{seed}_c{ntried}_l{lead}_r{rnd}.pkl'), 'wb') as fh: pickle.dump(dict(sol=sol, on=on, row=row), fh)
                if os.environ.get('S4_DUMP'): np.savez(os.path.join(os.environ['S4_DUMP'], f'{a.label}_{nm}_{seed}_c{ntried}_l{lead}_r{rnd}.npz'), obj_p=sol['obj_p'], obj_R=sol['obj_R'], cores=sol['cores'], **{f'X{bi}': x for bi, x in enumerate(sol['X'])})
    summ = dict(label=a.label, task=nm, seed=seed, summary=True, lp_s=round(t_lp, 1), wall=round(time.time() - t0, 1), n_tried=ntried, n_static_rejected=nrej,
                n_nlp_ok=sum(1 for r_ in rows if r_.get('nlp_ok')), final=best[0]['final'] if best else None,
                ok=bool(best and best[0]['ok']), robust=bool(best and best[0]['ok'] and best[0].get('final_fine', 9) < 0.01))
    if best is not None: np.savez(os.path.join(PL.RES_DIR, f'{a.label}_{nm}_{seed}.npz'), us=best[1])
    with open(os.path.join(PL.RES_DIR, 'bench.jsonl'), 'a') as fh:
        for r_ in rows + [summ]: fh.write(json.dumps(r_, default=float) + '\n')
    print('SUMMARY', json.dumps(summ, default=float), flush=True)


if __name__ == '__main__': main()
