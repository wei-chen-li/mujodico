"""End-to-end automated pipeline, one code path for every task (HANDOFF_general_pipeline.md section 3).
  scene -> kinematics -> LP prior (GPU block IPM, HiGHS fallback) -> conditional variables -> whole-grasp robot schedules ->
  environment schedules from the nominal path's geometry -> mode-fixed abstract model (IPOPT, exact Hessian) -> KSEED-style
  transfer (IK on every slot, force feed-forward, tracking ILC) -> honest rollout, dt/2 check.
  python auto_e2e.py <Task:seed> [--label L] [--cand 32] [--try 6] [--top 2]
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import plan as PL, lp as L, abstract as AB
if os.environ.get('AUTO_SOLVER', 'ipopt') == 'hybrid': os.environ.setdefault('JAX_PLATFORMS', 'cuda,cpu')   # S1: ALPAS needs the GPU (xfer_* modules setdefault 'cpu' on import)
import xfer_tool  # noqa: F401  (doc script paths)
from scene import Scene, load_task
from kin import Kin

SWITCH_JITTER = (0, 1)   # environment switch-knot variants tried per robot schedule (setting)
GAP_ON = 1e-3            # support counted as touching on the nominal path below this gap (m)
SLIDE_MIN = 1e-3         # support point displacement per knot above which an on-support slides (m)
ACCEPT_VIOL = 1e-2      # accept an abstract plan whose largest scaled constraint violation is below this (setting)
NLP_ITERS = int(os.environ.get('AUTO_NLP_ITERS', '1000'))        # IPOPT iteration cap for the abstract model (setting)
MAX_DELAY = float(os.environ.get('AUTO_DELAY', '0.0'))   # arrival rule: hold object motion until planned contacts are made (feedback on servo lag)
ILC_PASSES = int(os.environ.get('AUTO_ILC', '3'))
FPOS_PASSES = int(os.environ.get('AUTO_FPOS', '2'))   # guarded final-position correction passes (setting)
PACE = os.environ.get('AUTO_PACE_E2E', '0') == '1'   # servo-speed knot retiming in the transfer (setting under test)
INTERLEAVE = int(os.environ.get('AUTO_INTERLEAVE', '2'))   # step 7 rounds (setting; default since 2026-12-02 08:10)
INTERLEAVE_TOL = 0.005   # m: re-plan only if the solved object path left the nominal one by more than this
BATCH = os.environ.get('AUTO_BATCH', '1') == '1'   # S2 batched static checks + transfers (identical results)
WORKERS = int(os.environ.get('AUTO_WORKERS', '8'))
ROT_INIT = os.environ.get('AUTO_ROTINIT', '1') == '1'   # initial guess follows the nominal path's orientation (setting; default since 2026-12-02 ~10:50)
ROT_INIT_MIN = 0.2   # rad: rotation-following init only if the weighted goal orientation is this far from the start
FPOS_MAX = 0.05
FPOS_ROT = os.environ.get('AUTO_FPOS_ROT', '0') == '1'   # final-pose correction also corrects orientation when the task weights it
FPOS_ROT_MAX = 0.6   # rad     # largest accepted correction (m)        # tracking ILC passes
SOLVER = os.environ.get('AUTO_SOLVER', 'ipopt')   # abstract-model solver: ipopt | hybrid (S1: batched ALPAS on the GPU + IPOPT finetune, alpas_screen.py)


def nominal_path(S, AM, B, cand, way):
    """rest until the robot's scheduled contacts close (+ SETTLE), then follow the object-level path to the goal
    (orientation interpolated by path fraction)."""
    from scipy.spatial.transform import Rotation, Slerp
    import objpath
    o = AM.o; N = cand.shape[0]; kl = PL.for_sequence(B, cand)['k_lift']
    R0 = Rotation.from_quat(np.roll(o['start'][3:], -1)); Rg = Rotation.from_quat(np.roll(o['goal'][3:], -1)); sl = Slerp([0, 1], Rotation.concatenate([R0, Rg]))
    pos = objpath.resample(way, N + 1 - kl); out = []
    for k in range(N + 1):
        if k <= kl: out.append((np.array(o['start'][:3]), R0.as_matrix()))
        else:
            f = (k - kl) / max(N - kl, 1); out.append((pos[k - kl], sl([f]).as_matrix()[0]))
    return out


def env_schedules(S, AM, B, cand, path):
    """environment modes from the nominal object path: on where the support's gap is closed, slide where its point
    moves while on."""
    N = cand.shape[0]; out = []
    gaps = np.zeros((N, len(AM.sup))); disp = np.zeros((N, len(AM.sup)))
    for k in range(N):
        P, R = path[k + 1]; P0, R0 = path[k]
        for s_, sp in enumerate(AM.sup):
            pw = P + R @ sp['p']; gaps[k, s_] = float(AM.f_env(pw)[0]); disp[k, s_] = np.linalg.norm(pw - (P0 + R0 @ sp['p']))
    on0 = gaps <= GAP_ON
    for j in SWITCH_JITTER:
        on = on0.copy()
        if j:   # delay every off-switch by j knots (keep the support j knots longer)
            for s_ in range(on.shape[1]):
                idx = np.nonzero(on0[:, s_])[0]
                if len(idx) and idx[-1] < N - 1: on[idx[-1] + 1:min(N, idx[-1] + 1 + j), s_] = True
        slide = on & (disp > SLIDE_MIN)
        out.append(dict(on=on, slide=slide, jitter=j))
    return out


def corr_pose(sol, k, wk, corr):
    """corrected object pose at knot k and the map for slot cores: corr = [dp (3), rotvec (3)], applied with weight wk;
    the rotation turns the planned motion about the planned object position (the grasp rides rigidly with the object)."""
    from scipy.spatial.transform import Rotation
    corr = np.asarray(corr, float); P0 = sol['obj_p'][k]; Rc = Rotation.from_rotvec(wk * corr[3:6]).as_matrix() if corr.size > 3 else np.eye(3)
    P = P0 + wk * corr[:3]
    return P, Rc @ sol['obj_R'][k], (lambda c: P + Rc @ (np.asarray(c) - P0))


def next_corr(S, corr, x_final):
    """guarded final-pose correction update: position error always; orientation error only if the task's cost weights it."""
    from scipy.spatial.transform import Rotation
    o = S.objects[0]; a = o['qadr']; corr = np.asarray(corr, float); c2 = np.zeros(6); c2[:corr.size] = corr
    c2[:3] += o['goal'][:3] - x_final[a:a + 3]
    Qd = np.diag(np.asarray(S.task.Q)) if np.ndim(S.task.Q) == 2 else np.asarray(S.task.Q)
    if FPOS_ROT and Qd[a + 3:a + 7].max() > 0:
        err = Rotation.from_quat(np.roll(o['goal'][3:], -1)) * Rotation.from_quat(np.roll(x_final[a + 3:a + 7], -1)).inv()
        c2[3:] = (err * Rotation.from_rotvec(c2[3:])).as_rotvec()
    return c2


def corr_ok(c2):
    return np.linalg.norm(c2[:3]) <= FPOS_MAX and np.linalg.norm(c2[3:]) <= FPOS_ROT_MAX


def hybrid_chains(S, AM, B, c, T, on, pts, nrm, g0, npath, envs, rot_init=False):
    """AUTO_SOLVER=hybrid (S1): the candidate's environment schedules and their interleaving rounds; every round is ONE
    batched ALPAS call over the live chains + IPOPT finetune / cold fallback (alpas_screen.solve_hybrid). Same specs, round
    rule, acceptance and crash guard as the serial IPOPT path. Returns per env ([(sol, vmax, nlp_ok, env, rnd)], seconds)."""
    import alpas_screen as AS
    spec = lambda env, path: dict(on=on, env=env, pts=pts, nrm=nrm, grasp0=g0, objp0=[p_ for p_, _ in path], objR0=[R_ for _, R_ in path] if rot_init else None)
    def run(specs):
        t = time.time(); out = AS.solve_hybrid(AM, specs, T, max_iter=NLP_ITERS, accept_viol=ACCEPT_VIOL); dt = (time.time() - t) / len(specs); res = []
        for f, s_ in out:
            v = max(f.get('viol_by_group', {0: 0}).values()); f['alpas'] = s_['status']; f['alpas_pinf'] = s_['pinf']
            res.append((f, v, f['status'] == 'Solve_Succeeded' or v < ACCEPT_VIOL, dt))
        return res
    chains, secs, curs = [], [], []
    for env, (f, v, ok, dt) in zip(envs, run([spec(e, npath) for e in envs])): chains.append([(f, v, ok, env, 0)]); secs.append(dt); curs.append(npath)
    live = list(range(len(envs)))
    for rnd in range(1, INTERLEAVE + 1):
        idx, specs = [], []
        for j in live:
            ps, _, _, pe, _ = chains[j][-1]; cur = curs[j]
            dev = max(float(np.linalg.norm(ps['obj_p'][k] - cur[k][0])) for k in range(len(cur)))
            if dev < INTERLEAVE_TOL: continue
            cur = [(ps['obj_p'][k], ps['obj_R'][k]) for k in range(len(cur))]
            env2 = next((e_ for e_ in env_schedules(S, AM, B, c, cur) if e_['jitter'] == pe['jitter']), pe)
            if (~(np.asarray(env2['on']).any(1) | on.any(1))).any():   # = the CasADi build error of the serial path (constant balance row)
                print('INTERLEAVE round', rnd, 'schedule infeasible to build: a knot with neither support nor contact', flush=True); continue
            idx.append(j); specs.append(spec(env2, cur)); curs[j] = cur
        if not specs: break
        for j, sp_, (f, v, ok, dt) in zip(idx, specs, run(specs)): chains[j].append((f, v, ok, sp_['env'], rnd)); secs[j] += dt
        live = idx
    return list(zip(chains, secs))


def transfer(S, AM, IKs, B, on, sol, sim_true, metric, fine=2):
    import bench_tasks as T
    m = S.m; N = on.shape[0]; k_lift = int(np.argmax(on.any(1))) + 1
    Bc = dict(B); Bc['k_lift'] = k_lift; Bc['rest'] = [False] * N; cand = np.where(on, 0, len(B['R']))
    def run(corr):
        # corr: final-position correction, applied to the object path and every slot core from the first contact knot,
        # ramped linearly to the full value at the last knot (rigid shift of the planned motion)
        w = np.clip((np.arange(N + 1) - k_lift) / max(N - k_lift, 1), 0, 1)
        cp_ = [corr_pose(sol, k, w[k], corr) for k in range(N + 1)]; path = [(P_, R_) for P_, R_, _ in cp_]
        x = IKs.q0[IKs.qadr].copy(); X = [x.copy()]; cps = {}; errs = []
        for k in range(1, N + 1):
            P, R = path[k]; tg = {}
            for i, g in enumerate(AM.slots):
                c = cp_[k][2](sol['cores'][k, i])
                if on[k - 1, i]:
                    dv, gv = AM.f_obj(c, P, R); n = np.array(gv).ravel(); n /= np.linalg.norm(n)
                    tg[g] = c - PL.SQ_GEO * n; cps[(k - 1, i)] = (R.T @ (c - AM.rad[g] * n - P), R.T @ n)
                else: tg[g] = c
            x, e = IKs.solve(x, (P, R), tg, []); X.append(x.copy()); errs.append(e)
            if os.environ.get('AUTO_TRACE') == '1':   # non-slot robot geoms that can touch the object: distance in the planned configuration
                import mujoco
                og = S.objects[0]['geoms']; ft = np.zeros(6)
                ns = [g for g in range(m.ngeom) if m.geom_bodyid[g] in S.robot and g not in AM.slots and any((m.geom_contype[g] & m.geom_conaffinity[o]) or (m.geom_contype[o] & m.geom_conaffinity[g]) for o in og)]
                if ns: print('TRACE knot', k, 'non-slot robot geom - object mm', [round(1e3 * min(mujoco.mj_geomDistance(IKs.m, IKs.d, g, o, 0.2, ft) for o in og), 1) for g in ns], flush=True)
        X = np.array(X); Bk = Bc
        if PACE:   # retime knots so no joint moves faster than its servo tracks (plan.knot_times, model-derived); total time fixed
            Bk = dict(Bc); Bk['tk'], _ = PL.knot_times(X, PL.joint_speed_limits(S, IKs), S.task.horizon * S.m.opt.timestep)
        us, Xs, info = PL.rollout_plan(S, Bk, IKs, X, cand, None, cps, path, sim_true, metric, forces=sol['forces'], max_delay=MAX_DELAY, passes=ILC_PASSES)
        return us, Xs, errs
    corr = np.zeros(6); us, Xs, errs = run(corr); fin0 = float(metric(S.task, Xs[-1])); oa = S.objects[0]['qadr']; npos = 0
    for it in range(FPOS_PASSES):   # guarded final-position correction: keep only if the judge's metric improves
        if fin0 < 0.01 or not np.isfinite(Xs[-1]).all(): break
        c2 = next_corr(S, corr, Xs[-1])
        if not corr_ok(c2): break
        us2, Xs2, errs2 = run(c2); f2 = float(metric(S.task, Xs2[-1]))
        if not f2 < fin0: break
        corr, us, Xs, errs, fin0, npos = c2, us2, Xs2, errs2, f2, it + 1
    fin = float(metric(S.task, Xs[-1])); out = dict(final=fin, ok=fin < 0.01, ik_err_max=float(max(errs)), fpos=npos)
    if os.environ.get('AUTO_TRACE') == '1':
        import mujoco
        d = mujoco.MjData(m); ft = np.zeros(6); oa = S.objects[0]['qadr']; Tt = np.arange(len(Xs)) * m.opt.timestep; dtk = Tt[-1] / N
        print('TRACE ik err per knot (mm)', np.round(1e3 * np.array(errs), 1).tolist(), flush=True)
        for k in range(0, len(Xs), max(1, len(Xs) // 15)):
            d.qpos[:] = Xs[k, :m.nq]; mujoco.mj_kinematics(m, d); kn = min(int(Tt[k] / dtk), N)
            dist = [round(1e3 * min(mujoco.mj_geomDistance(m, d, g, e, 0.1, ft) for e in S.objects[0]['geoms']), 1) for g in AM.slots]
            dev = [round(1e3 * float(np.linalg.norm(sol['cores'][kn, i] - d.geom_xpos[g])), 1) for i, g in enumerate(AM.slots)]
            print('TRACE dxyz slot0 mm', np.round(1e3 * (d.geom_xpos[AM.slots[0]] - sol['cores'][kn, 0]), 1).tolist(), 'slot2', np.round(1e3 * (d.geom_xpos[AM.slots[2]] - sol['cores'][kn, 2]), 1).tolist()); print(f'TRACE t {Tt[k]:.2f} knot {kn:2d} cube {np.round(Xs[k, oa:oa + 3], 3).tolist()} plan {np.round(sol["obj_p"][kn], 3).tolist()} | slot-cube mm {dist} | slot vs plan mm {dev}', flush=True)
    if out['ok'] and fine:
        nm = type(S.task).__name__; fname = nm + f'F{fine}T'
        if fname not in T.TASKS:
            if hasattr(T.TASKS[nm], 'DT'): xfer_tool.fine_alg(nm, fine)
            else:
                import pace_tasks; pace_tasks.fine_tc(nm, fine)
        Xf = np.asarray(sim_true(T.TASKS[fname](S.seed), np.repeat(us, fine, 0)))[::fine]; out['final_fine'] = float(metric(S.task, Xf[-1]))
    return us, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('task'); ap.add_argument('--label', default='E2E'); ap.add_argument('--cand', type=int, default=32)
    ap.add_argument('--try', dest='ntry', type=int, default=6); ap.add_argument('--shard', default='', help='i/n: this process handles statically feasible candidates of rank i mod n (merge with merge_shards.py)'); ap.add_argument('--top', type=int, default=2); ap.add_argument('--K', type=int, default=12)
    a = ap.parse_args()
    if SOLVER == 'hybrid':   # S1: ALPAS on the GPU (float64 only inside its calls); everything else on the CPU device as before
        import alpas_screen as AS, jax   # (no JAX computation / device init before the S2 fork pool below)
    import chain   # S3 hook: tasks whose cost-weighted bodies are joint chains (no cost-weighted free body) -> chain.py (base law); no-op otherwise
    if chain.dispatch(a.task, a.label): return
    import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
    from simtools import sim_true, metric
    nm, _, sd = a.task.partition(':'); seed = int(sd or 0); t0 = time.time()
    S = Scene(load_task(nm, seed)); S.seed = seed; K_ = Kin(S, 2000); B = L.build(S, K_, Kreg=a.K); AM = AB.AbstractModel(S, K_); IKs = PL.IK(S, K_)
    pool = None
    if BATCH:   # S2 (batch_xfer.py): fork pool for static checks + transfer IK (before any JAX computation); light judge
        import batch_xfer as BX; pool = BX.SeedPool(S, AM, IKs, WORKERS); sim_true = BX.sim_true_light
    if SOLVER == 'hybrid': jax.config.update('jax_default_device', jax.devices('cpu')[0])   # S1: only ALPAS uses the GPU
    m = S.m; T = S.task.horizon * m.opt.timestep
    from scipy.spatial.transform import Rotation as _Rt
    _o = S.objects[0]; _Qd = np.diag(np.asarray(S.task.Q)) if np.ndim(S.task.Q) == 2 else np.asarray(S.task.Q)
    _need = (_Rt.from_quat(np.roll(_o['goal'][3:], -1)) * _Rt.from_quat(np.roll(_o['start'][3:], -1)).inv()).magnitude()
    rot_init = ROT_INIT and _Qd[_o['qadr'] + 3:_o['qadr'] + 7].max() > 0 and _need > ROT_INIT_MIN   # only when the task requires turning the object
    import objpath; t_p = time.time(); way, way_info = objpath.plan(S, AM); print('object path:', way_info, f'{time.time() - t_p:.1f} s', flush=True)
    cache = os.path.join(PL.RES_DIR, f'lp_{nm}_{seed}_K{a.K}' + ('_fc' if os.environ.get('LP_FCAP') == '1' else '') + '.npz'); t1 = time.time()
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
    sh_i, sh_n = (int(a.shard.split('/')[0]), int(a.shard.split('/')[1])) if a.shard else (0, 1)
    if SOLVER == 'hybrid' and len(C): AS.prewarm(AM, T, C[0].shape[0])   # solver load / compile overlaps the static checks
    t_abs = [0.0]
    rows = []; best = None; Pn = len(B['R']); ntried = 0; n_static_rej = [0]; seen_free = set()
    gen = BX.candidate_static(pool, B, [c for _, c in scored]) if BATCH else None; pending = []
    for ci, ((rmf, sl), c) in enumerate(scored):
        if ntried >= a.ntry or (not a.shard and sum(1 for r_ in rows if r_.get('nlp_ok') and not r_.get('round')) >= a.top): break
        on = c < Pn
        pts = np.array([B['R'][c[-1, i]]['c_body'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
        nrm = np.array([B['R'][c[-1, i]]['n'] if c[-1, i] < Pn else np.zeros(3) for i in range(c.shape[1])])
        if BATCH:   # same decisions as the serial rule below (S2-verified), computed in the pool with look-ahead
            idx, ok_g, g0, rej = next(gen); assert idx == ci
            if rej: n_static_rej[0] += 1; continue
            gp, gr, gc = g0
        else:
            ok_g, gp, gr, gc = AM.static_grasp(on[-1], nrm)      # exact single-knot grasp check in the abstract model
            if not ok_g:   # region assignment is a hint: retry with contacts anywhere on the object (same slots)
                ok_g, gp, gr, gc = AM.static_grasp(on[-1], nrm, ncos=-1.0)
                if not ok_g or tuple(on[-1]) in seen_free: n_static_rej[0] += 1; continue
                seen_free.add(tuple(on[-1]))
        rank = ntried; ntried += 1
        if a.shard and rank % sh_n != sh_i: continue          # another shard handles this candidate
        npath = nominal_path(S, AM, B, c, way); envs = env_schedules(S, AM, B, c, npath)
        pre = hybrid_chains(S, AM, B, c, T, on, pts, nrm, (gp, gr, gc), npath, envs, rot_init) if SOLVER == 'hybrid' else None
        for je, env in enumerate(envs):
            t2 = time.time()
            if pre is not None: sols, dt_ = pre[je]; t2 -= dt_; t_abs[0] += dt_   # (hybrid: solved above, batched)
            else:
              sol = AM.solve(on, T, pts=pts, nrm=nrm, env=env, grasp0=(gp, gr, gc), max_iter=NLP_ITERS, objp0=[p_ for p_, _ in npath], objR0=[R_ for _, R_ in npath] if rot_init else None)
              vmax = max(sol.get('viol_by_group', {0: 0}).values()); nlp_ok = sol['status'] == 'Solve_Succeeded' or vmax < ACCEPT_VIOL
              sols = [(sol, vmax, nlp_ok, env, 0)]; cur = npath
              for rnd in range(1, INTERLEAVE + 1):   # step 7: the solved object path becomes the nominal path; schedules re-derived, re-solved
                  ps, _, _, pe, _ = sols[-1]
                  dev = max(float(np.linalg.norm(ps['obj_p'][k] - cur[k][0])) for k in range(len(cur)))
                  if dev < INTERLEAVE_TOL: break
                  cur = [(ps['obj_p'][k], ps['obj_R'][k]) for k in range(len(cur))]
                  env2 = next((e_ for e_ in env_schedules(S, AM, B, c, cur) if e_['jitter'] == pe['jitter']), pe)
                  try: sol2 = AM.solve(on, T, pts=pts, nrm=nrm, env=env2, grasp0=(gp, gr, gc), max_iter=NLP_ITERS, objp0=[p_ for p_, _ in cur], objR0=[R_ for _, R_ in cur] if rot_init else None)
                  except RuntimeError as e_: print('INTERLEAVE round', rnd, 'schedule infeasible to build:', repr(e_)[:80], flush=True); break   # e.g. a knot with neither support nor contact
                  v2 = max(sol2.get('viol_by_group', {0: 0}).values()); sols.append((sol2, v2, sol2['status'] == 'Solve_Succeeded' or v2 < ACCEPT_VIOL, env2, rnd))
              t_abs[0] += time.time() - t2
            for sol, vmax, nlp_ok, env, rnd in sols:   # every round's plan goes to the transfer; the rollout decides
                row = dict(label=a.label, task=nm, seed=seed, grasp=[int(v) for v in c[-1]], jitter=env['jitter'], round=rnd, viol_groups={k_: v_ for k_, v_ in sol.get('viol_by_group', {}).items() if v_ > 1e-3}, robot_on=[[int(v) for v in r_] for r_ in on.T], env_on=[[int(v) for v in r_] for r_ in env['on'].T], nlp=sol['status'], nlp_iters=sol['iters'],
                           nlp_s=round(time.time() - t2, 1), nlp_viol=vmax, nlp_ok=bool(nlp_ok), plan_goal_err=float(np.linalg.norm(sol['obj_p'][-1] - S.objects[0]['goal'][:3])), base_rot_max=float(np.linalg.norm(sol['base_rv'], axis=1).max()), f_robot=[round(float(np.linalg.norm(v)), 3) for kk, v in sorted(sol['forces'].items(), key=str)][:12])
                row['cand_rank'] = rank
                if pre is not None: row.update(solver=sol.get('solver'), alpas=sol.get('alpas'), alpas_pinf=sol.get('alpas_pinf'))
                if nlp_ok and BATCH: pending.append((len(rows), on, sol))     # transfer deferred to one batched call (S2)
                elif nlp_ok:
                    us, res = transfer(S, AM, IKs, B, on, sol, sim_true, metric); row.update(res)
                    row['key'] = (max(res['final'], res.get('final_fine', res['final'])) if res['ok'] else 10 + res['final'])
                    if best is None or row['key'] < best[0]['key']: best = (row, us)
                    if a.shard:
                        os.makedirs(os.path.join(PL.RES_DIR, 'shards'), exist_ok=True)
                        np.savez(os.path.join(PL.RES_DIR, 'shards', f"{a.label}_{nm}_{seed}_r{rank}_j{env['jitter']}_d{rnd}.npz"), us=us)
                rows.append(row)
                if not BATCH: print('ROW', json.dumps(row, default=float), flush=True)
    if BATCH:
        outs = BX.transfer_batch(pool, S, AM, IKs, B, [(on_, sol_) for _, on_, sol_ in pending], sim_true, metric) if pending else []
        for (ri, _, _), (us, res) in zip(pending, outs):    # serial order -> same best
            row = rows[ri]; row.update(res); row['key'] = (max(res['final'], res.get('final_fine', res['final'])) if res['ok'] else 10 + res['final'])
            if best is None or row['key'] < best[0]['key']: best = (row, us)
            if a.shard:
                os.makedirs(os.path.join(PL.RES_DIR, 'shards'), exist_ok=True)
                np.savez(os.path.join(PL.RES_DIR, 'shards', f"{a.label}_{nm}_{seed}_r{row['cand_rank']}_j{row['jitter']}_d{row['round']}.npz"), us=us)
        for r_ in rows: print('ROW', json.dumps(r_, default=float), flush=True)
        pool.close()
    summ = dict(label=a.label, task=nm, seed=seed, summary=not a.shard, shard_summary=a.shard or None, lp_s=round(t_lp, 1), wall=round(time.time() - t0, 1), n_tried=ntried, n_static_rejected=n_static_rej[0],
                n_nlp_ok=sum(1 for r_ in rows if r_.get('nlp_ok')), final=best[0]['final'] if best else None,
                ok=bool(best and best[0]['ok']), robust=bool(best and best[0]['ok'] and best[0].get('final_fine', 9) < 0.01),
                solver=SOLVER, abstract_s=round(t_abs[0], 1))
    if SOLVER == 'hybrid': summ['alpas_prewarm_s'] = round(sum(AS.PREWARM_S), 1)
    if best is not None and not a.shard: np.savez(os.path.join(PL.RES_DIR, f'{a.label}_{nm}_{seed}.npz'), us=best[1])
    with open(os.path.join(PL.RES_DIR, 'bench.jsonl'), 'a') as fh:
        for r_ in rows + [summ]: fh.write(json.dumps(r_, default=float) + '\n')
    print('SUMMARY', json.dumps(summ, default=float), flush=True)


if __name__ == '__main__': main()
