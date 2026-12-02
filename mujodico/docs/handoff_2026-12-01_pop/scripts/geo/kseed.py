"""KSEED (HANDOFF_geometry_scaling.md 2.5): generic hand-off from an abstract contact plan to initial controls, using
only MuJoCo kinematics (no task-specific geometry). Replaces xfer_grip.py's hand-written rules for E4 (HK1).

Inputs per knot k: object pose (from the plan), slot target points (world), slot -> contact flag, slot forces on the
object. Steps:
 1. Robot path: damped least squares on the actuated joints q_k so that every slot geom centre reaches its target
    (MuJoCo mj_jacGeom), warm-started from q_{k-1}, joint limits clipped, regularized toward q_{k-1}.
 2. Pre-phase: the time to move from the task's start configuration to q_0* (the IK solution of knot 0, which also
    sets e.g. the wrist yaw and the travel the planar plan does not contain) at per-joint speed bounds; the plan's
    knots are spread over the remaining horizon minus a hold.
 3. Controls (position servos): target = q_k + J_slot^T F_slot / kp_actuator on contact knots (force feed-forward;
    F = force of the slot ON the object, so the servo holds it), plus a contact-normal offset `delta` into the patch.
 4. Rollout P0 under the stated law, dt/2 check on the best plan (same judge code as xfer_grip.py).
Pinch plans (pinch_lift X (N+1, 5)) map to world targets through the plan frame: the object's y-z plane with the
object yaw wrapped to the nearest face pair (the abstract model's frame, not a hand-off rule).

  python kseed.py --task GripperCubeLift --plans 'results/geo/rnd_auto_Y_s{seed}_plans.npz' --seeds 40,41 --label KS --out results/geo/p0.jsonl
"""
import os, sys, json, time, argparse
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
H = 'mujodico/docs'
for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
           'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts',
           'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts', 'handoff_2026-11-29_local/scripts',
           'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_liftstack/scripts'):
    sys.path.insert(0, os.path.join(H, dd))
import numpy as np

PAD_D = 0.045
YAW_GOAL = os.environ.get('KSEED_YAW_GOAL', '0') == '1'   # apply the task's goal yaw along the carry (stack)


class Robot:
    """actuated position-servo joints of a MuJoCo model + slot geoms."""
    def __init__(self, m, slots, fix=()):
        import mujoco
        self.m = m; self.d = mujoco.MjData(m); self.mj = mujoco
        self.act = [i for i in range(m.nu) if m.joint(int(m.actuator_trnid[i, 0])).name not in fix]; self.jnt = [int(m.actuator_trnid[i, 0]) for i in self.act]
        self.qadr = [int(m.jnt_qposadr[j]) for j in self.jnt]; self.dadr = [int(m.jnt_dofadr[j]) for j in self.jnt]
        self.kp = np.array([m.actuator_gainprm[i, 0] for i in self.act])
        self.lo = np.array([m.jnt_range[j, 0] for j in self.jnt]); self.hi = np.array([m.jnt_range[j, 1] for j in self.jnt])
        self.slots = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, s) for s in slots]

    def fk(self, qfull, q):
        d = self.d; d.qpos[:] = qfull; d.qpos[self.qadr] = q; self.mj.mj_kinematics(self.m, d); self.mj.mj_comPos(self.m, d)
        return np.array([d.geom_xpos[g] for g in self.slots])

    def jac(self, g):
        Jp = np.zeros((3, self.m.nv)); Jr = np.zeros((3, self.m.nv)); self.mj.mj_jacGeom(self.m, self.d, Jp, Jr, g)
        return Jp[:, self.dadr]

    def ik(self, qfull, q0, targets, w=None, reg=1e-2, q_post=None, post=0.0):
        """bounded damped least squares: min |slot(q) - target|^2 + reg^2 |q - q0|^2 + post^2 |q - q_post|^2 (posture term
        toward the robot's rest configuration: among equivalent solutions prefer the centred / symmetric one), joint limits
        as bounds."""
        from scipy.optimize import least_squares
        w = np.ones(len(self.slots)) if w is None else w; T = np.asarray(targets)
        qp = q0 if q_post is None else q_post
        # joint-limit centring (classic generic secondary objective): each joint is pulled toward the middle of its range,
        # normalized by the range, so among equivalent solutions the one far from all limits wins (for a parallel gripper:
        # equal jaw openings, wrist centred between the pads, no tilt); wide-range joints are barely affected
        mid = 0.5 * (self.lo + self.hi); rng = np.maximum(self.hi - self.lo, 1e-9); lim = getattr(self, 'lim_w', 0.0)
        def res(q): return np.r_[((self.fk(qfull, q) - T) * w[:, None]).ravel(), reg * (q - q0), post * (q - qp), lim * (q - mid) / rng]
        def jac(q):
            self.fk(qfull, q)
            return np.vstack([np.vstack([self.jac(g) * w[i] for i, g in enumerate(self.slots)]), reg * np.eye(len(q)), post * np.eye(len(q)),
                              lim * np.diag(1.0 / rng)])
        x0 = np.clip(q0, self.lo + 1e-9, self.hi - 1e-9)
        r = least_squares(res, x0, jac=jac, bounds=(self.lo, self.hi), xtol=1e-10, ftol=1e-12, max_nfev=200)
        q = r.x
        return q, float(np.abs(T - self.fk(qfull, q)).max())


_SIDE3 = [(1., 0., 0.), (-1., 0., 0.), (0., 1., 0.), (0., -1., 0.)]     # grip3d contact modes 0-3 (cube frame)


def plan_world3d(task, X, U):
    """grip3d plan (cube frame, cube yaw 0) -> world through the cube's actual pose (yaw NOT wrapped: the plan's frame is
    the cube's own frame)."""
    from bench_tasks import _qpos_adr
    m = task.model; a = _qpos_adr(m, 'cubeA'); pa = np.asarray(task.x_0[a:a + 3], float)
    qa = task.x_0[a + 3:a + 7]; ya = 2 * np.arctan2(qa[3], qa[0])
    Rz = np.array([[np.cos(ya), -np.sin(ya), 0], [np.sin(ya), np.cos(ya), 0], [0, 0, 1.]])
    N = len(U); X = np.asarray(X)
    obj = np.array([pa + Rz @ (X[k, :3] - X[0, :3]) for k in range(N + 1)])
    # object yaw along the plan: the task's goal yaw is applied in proportion to the horizontal carry progress (the cube
    # model only translates; rotation of a held object comes from the wrist). No goal yaw change -> constant frame.
    qg = task.x_goal[a + 3:a + 7]; yg = 2 * np.arctan2(qg[3], qg[0]); dyaw = (yg - ya + np.pi) % (2 * np.pi) - np.pi if YAW_GOAL else 0.0
    dxy = np.linalg.norm(X[-1, :2] - X[0, :2]); prog = np.clip(np.linalg.norm(X[:, :2] - X[0, :2], axis=1) / max(dxy, 1e-9), 0, 1) if dxy > 1e-3 else np.zeros(N + 1)
    Rk = [np.array([[np.cos(ya + dyaw * p_), -np.sin(ya + dyaw * p_), 0], [np.sin(ya + dyaw * p_), np.cos(ya + dyaw * p_), 0], [0, 0, 1.]]) for p_ in prog]
    tg = np.zeros((N + 1, 2, 3)); con = np.zeros((N + 1, 2), bool); F = np.zeros((N + 1, 2, 3)); nrm = np.zeros((N + 1, 2, 3))
    for k in range(N + 1):
        for i, (cx, cy) in enumerate(((3, 4), (5, 6))):
            tg[k, i] = obj[k] + Rk[k] @ np.array([X[k, cx] - X[k, 0], X[k, cy] - X[k, 1], X[k, 7] - PAD_D - X[k, 2]])
    mL = U[:, 6:15].argmax(1); mR = U[:, 15:24].argmax(1)
    for k in range(N):
        for i, md in enumerate((mL[k], mR[k])):
            if md < 4:
                for kk in (k, k + 1):
                    con[kk, i] = True; F[kk, i] = Rk[kk] @ U[k, 3 * i:3 * i + 3]; nrm[kk, i] = Rk[kk] @ np.array(_SIDE3[md])
    return obj, tg, con, F, nrm, ya


def plan_world(task, X, U, normals=None):
    if np.asarray(X).shape[1] == 8: return plan_world3d(task, X, U)
    """pinch plan -> per-knot object centre (world), slot targets (world), contact flags, slot forces ON the object (world),
    contact normals (world)."""
    from bench_tasks import _qpos_adr
    m = task.model; a = _qpos_adr(m, 'cubeA'); pa = np.asarray(task.x_0[a:a + 3], float)
    qa = task.x_0[a + 3:a + 7]; ya = 2 * np.arctan2(qa[3], qa[0]); ya -= np.round(ya / (np.pi / 2)) * (np.pi / 2)
    ey = np.array([-np.sin(ya), np.cos(ya), 0.]); ez = np.array([0., 0., 1.])
    N = len(U); X = np.asarray(X)
    obj = np.array([pa + ey * (X[k, 0] - X[0, 0]) + ez * (X[k, 1] - X[0, 1]) for k in range(N + 1)])
    tg = np.zeros((N + 1, 2, 3)); con = np.zeros((N + 1, 2), bool); F = np.zeros((N + 1, 2, 3)); nrm = np.zeros((N + 1, 2, 3))
    M = (U.shape[1] - 4) // 2
    nrm2 = normals if normals is not None else [(1., 0.), (-1., 0.), (0., 1.)]     # M1a faces (y, z)
    P = len(nrm2); faces = [ey * n[0] + ez * n[1] for n in nrm2]
    mL = U[:, 4:4 + M].argmax(1); mR = U[:, 4 + M:4 + 2 * M].argmax(1)
    for k in range(N + 1):
        for i, col in enumerate((2, 3)):
            tg[k, i] = obj[k] + ey * (X[k, col] - X[k, 0]) + ez * (X[k, 4] - PAD_D - X[k, 1])
    for k in range(N):
        for i, md in enumerate((mL[k], mR[k])):
            if md < P:
                f = ey * U[k, 2 * i] + ez * U[k, 2 * i + 1]
                for kk in (k, k + 1):
                    con[kk, i] = True; F[kk, i] = f; nrm[kk, i] = faces[md]
    return obj, tg, con, F, nrm, ya


def build_us(task, X, U, slots=('pad0', 'padr0'), t_hold=0.3, delta=0.002, v_lin=0.4, v_ang=2.0, ff=True, normals=None, fix=(), pre='overlap', post=0.0, lim=0.0):
    from bench_tasks import _qpos_adr
    m = task.model; R = Robot(m, slots, fix); R.lim_w = lim; N = len(U)
    obj, tg, con, F, nrm, ya = plan_world(task, X, U, normals)
    a = _qpos_adr(m, 'cubeA'); qfull = np.asarray(task.x_0[:m.nq], float).copy()
    qs = qfull[R.qadr].copy()
    Q = np.zeros((N + 1, len(qs))); res = []
    qprev = qs
    for k in range(N + 1):
        qf = qfull.copy(); qf[a:a + 3] = obj[k]
        T = tg[k] - nrm[k] * delta * con[k][:, None]          # contact: aim delta into the patch
        q, e = R.ik(qf, qprev, T, q_post=qs, post=post); Q[k] = q; res.append(e); qprev = q
    # pre-phase: start config -> Q[0] at the speed bounds (slides v_lin, hinges v_ang)
    isl = np.array([m.jnt_type[j] == R.mj.mjtJoint.mjJNT_SLIDE for j in R.jnt])
    dq = np.abs(Q[0] - qs); t_pre = max(0.2, float(np.max(np.where(isl, dq / v_lin, dq / v_ang))))
    t_travel = t_pre; ramp = None
    if pre == 'overlap':   # no separate pre-phase: the first knot's IK target absorbs the travel, the plan keeps its full time
        t_pre = 0.0
    elif pre == 'ramp':    # xfer_grip's rule, generic: the start discrepancy (qs - Q0) decays linearly over t_travel while
        # the plan runs; the plan is delayed only if the first contact knot (minus 2 approach knots) would come earlier
        T_tot0 = task.horizon * m.opt.timestep; ck = np.nonzero(con.any(1))[0]; k_near = max(int(ck[0]) - 2, 0) if len(ck) else N
        dt0 = (T_tot0 - t_hold) / N; t_pre = max(0.0, t_travel - k_near * dt0)
        if t_pre > 0: dt1 = (T_tot0 - t_hold - t_pre) / N; t_pre = max(0.0, t_travel - k_near * dt1)
        ramp = (qs - Q[0], t_travel)
    T_tot = task.horizon * m.opt.timestep; dt_a = (T_tot - t_hold - t_pre) / N
    if ramp is not None:
        tk = t_pre + dt_a * np.arange(N + 1); Qk = Q.copy()
    else:
        tk = np.r_[0.0, t_pre + dt_a * np.arange(N + 1)] if t_pre > 0 else dt_a * np.arange(N + 1); Qk = np.vstack([qs, Q]) if t_pre > 0 else np.vstack([qs, Q[1:]])
    # force feed-forward on contact knots: tau = J^T F (slot pushes the object with F) -> target offset tau / kp
    FF = np.zeros_like(Qk)
    if ff:
        for k in range(N + 1):
            if not con[k].any(): continue
            qf = qfull.copy(); qf[a:a + 3] = obj[k]; R.fk(qf, Q[k])
            tau = sum(R.jac(g).T @ F[k, i] for i, g in enumerate(R.slots) if con[k, i])
            FF[k if ramp is not None else (k + 1 if t_pre > 0 else max(k, 1))] = tau / R.kp
    t = np.arange(task.horizon) * m.opt.timestep + m.opt.timestep
    off = np.asarray(getattr(task, 'u_offset', np.zeros(m.nu)), float)
    tgt = np.tile(np.asarray(task.u_ref, float) + off, (len(t), 1))
    for j, ai in enumerate(R.act): tgt[:, ai] = np.interp(t, tk, Qk[:, j] + FF[:, j])
    if ramp is not None:
        d0, tt = ramp; w = 1.0 - np.clip(t / max(tt, 1e-6), 0, 1)
        for j, ai in enumerate(R.act): tgt[:, ai] += w * d0[j]
    us = np.clip(tgt - off, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
    return us, dict(t_pre=round(t_pre, 3), dt_a=dt_a, ik_err=float(max(res)), wrz=float(Q[N, [m.joint(jj).name for jj in R.jnt].index('wrz')]) if 'wrz' in [m.joint(jj).name for jj in R.jnt] else 0.0, ya=float(ya))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='GripperCubeLiftAligned'); ap.add_argument('--plans', required=True)
    ap.add_argument('--seeds', required=True); ap.add_argument('--law', default='honest', choices=['honest', 'base'])
    ap.add_argument('--out', required=True); ap.add_argument('--label', default='KS'); ap.add_argument('--save-us', default='')
    ap.add_argument('--delta', type=float, default=0.002); ap.add_argument('--no-ff', action='store_true')
    ap.add_argument('--fine', type=int, default=2); ap.add_argument('--select', default='dt', choices=['dt', 'robust'], help='robust: every plan solving at dt is also rolled at dt/fine; keep the best max(dt, dt/fine) score'); ap.add_argument('--top', type=int, default=8); ap.add_argument('--patches', default='', help='planar patch npz of a gen_pinch plan'); ap.add_argument('--pre', default='overlap', choices=['sep', 'overlap', 'ramp']); ap.add_argument('--post', type=float, default=0.0); ap.add_argument('--lim', type=float, default=0.003); ap.add_argument('--fix', default='', help='comma list of joints held at their start (not in the IK)')
    a = ap.parse_args()
    if a.law == 'honest':
        import tgate_patch, truestep_patch
        tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
    import bench_tasks as T, pace_tasks
    from simtools import sim_true, metric
    from bench_tasks import _qpos_adr
    normals = [tuple(v) for v in np.load(a.patches)['n']] if a.patches else None
    rows = []
    for s in map(int, a.seeds.split(',')):
        f = a.plans.format(seed=s)
        if not os.path.exists(f): print('missing', f); continue
        z = np.load(f); task = T.TASKS[a.task](s); best = None
        for i in range(min(a.top, len(z['X']))):
            t1 = time.time()
            us, info = build_us(task, z['X'][i], z['U'][i], delta=a.delta, ff=not a.no_ff, normals=normals, fix=tuple(x for x in a.fix.split(',') if x), pre=a.pre, post=a.post, lim=a.lim)
            Xs = np.asarray(sim_true(task, us)); met = [metric(task, x) for x in Xs]
            ad = _qpos_adr(task.model, 'cubeA')
            r = dict(label=a.label, task=a.task, seed=s, plan=i, law=a.law, plan_cost=float(z['cost'][i]) if 'cost' in z.files else None,
                     final=met[-1], held5=max(met[-6:]), ok=met[-1] < 0.01, cube_dz=float(Xs[-1, ad + 2] - task.x_0[ad + 2]),
                     sim_s=round(time.time() - t1, 2), **info)
            if a.select == 'robust' and a.fine and r['ok']:
                n = a.fine; fname = a.task + f'F{n}T'
                if fname not in T.TASKS: pace_tasks.fine_tc(a.task, n)
                Xf = np.asarray(sim_true(T.TASKS[fname](s), np.repeat(us, n, 0)))[::n]; r['final_fine'] = float(metric(task, Xf[-1]))
            r['key'] = (max(r['final'], r.get('final_fine', r['final'])) if r['ok'] else 10 + r['final']) if a.select == 'robust' else r['final']
            rows.append(r); print(json.dumps(r), flush=True)
            if best is None or r['key'] < best[0]['key']: best = (r, us)
        if best is not None and a.save_us:   # best plan per seed only (file-count quota)
            os.makedirs(a.save_us, exist_ok=True); np.savez(os.path.join(a.save_us, f'{a.label}_{a.task}_{s}.npz'), us=best[1])
        if best is not None and a.fine:
            n = a.fine; fname = a.task + f'F{n}T'
            if fname not in T.TASKS: pace_tasks.fine_tc(a.task, n)
            tf = T.TASKS[fname](s)
            Xf = np.asarray(sim_true(tf, np.repeat(best[1], n, 0)))[::n]; mf = [metric(task, x) for x in Xf]
            r = dict(label=a.label + f'_dt/{n}', task=a.task, seed=s, plan=best[0]['plan'], law=a.law, final=mf[-1], ok=mf[-1] < 0.01,
                     robust=bool(best[0]['ok'] and mf[-1] < 0.01))
            rows.append(r); print(json.dumps(r), flush=True)
    with open(a.out, 'a') as fh:
        for r in rows: fh.write(json.dumps(r, default=float) + '\n')


if __name__ == '__main__': main()
