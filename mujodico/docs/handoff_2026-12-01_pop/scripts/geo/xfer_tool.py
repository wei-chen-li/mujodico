"""XFER + P0 for M4p pinch_allegro plans -> AllegroBBarLift20H controls (planar reduction across the bar).

Wrist: yaw -> bar yaw and along-bar offset -> 0 while high (prefix if the plan descends earlier), then the planned path in
the plane across the bar (y_plane = wrist-frame x). Fingers: per plan knot, IK (handik, wrist at the origin, yaw 0) puts
ff / mf / rf at the planned finger-group point (spread +-0.04 along the bar) and the thumb at its point; on contact steps the
targets go SQ inward past the surface (as the scripted pinch, TA.pinch_fingers 'inward'). Joint targets are interpolated
onto the task grid. Run from mujodico-main-dev/ (mujodico venv).
  python xfer_allegro.py --plans 'results/e2/algr_s{seed}_plans.npz' --seeds 0,1 --law honest --out results/e6/p0.jsonl --save-us results/e6/us
"""
import os, sys, json, time, argparse
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
H = 'mujodico/docs'
for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts',
           'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts',
           'handoff_2026-11-29_local/scripts', 'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_allegro/scripts',
           'handoff_2026-11-30_liftstack/scripts'):
    sys.path.insert(0, os.path.join(H, dd))
import numpy as np
import mujoco

SPREAD = 0.04


def _ik_targets(m, HK, g, X, sq, force=None):
    """per knot finger joint qpos (16,) by IK in the wrist frame; X (N+1, 8) plan states; sq (N+1, 2) inward offsets."""
    import bench_tasks as T
    wa = T._qpos_adr(m, 'wx'); fa = T._qpos_adr(m, 'ffj0')
    q = np.zeros(m.nq)
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE: q[m.jnt_qposadr[j] + 3] = 1.0
    q[wa:wa + 6] = 0.0; q[T._qpos_adr(m, 'thj0')] = 1.4
    fj = sum([HK.FINGER_JOINTS[f] for f in ('ff', 'mf', 'rf')], []); tj = HK.FINGER_JOINTS['th']
    out = []; err = []
    for k in range(len(X)):
        yF, zF, yT, zT, yw, zw = X[k, 2:8]
        xf, zf = yF - yw - sq[k, 0], zF - zw; xt, zt = yT - yw + sq[k, 1], zT - zw
        q, e1 = HK.ik(m, q, {g['ff']: [xf, SPREAD, zf], g['mf']: [xf, 0, zf], g['rf']: [xf, -SPREAD, zf]}, fj, iters=400)
        q, e2 = HK.ik(m, q, {g['th']: [xt, 0, zt]}, tj, iters=400)
        qf = q[fa:fa + 16].copy()
        if force is not None and force[k] is not None:   # force-based squeeze: dq = J^T f / kp per tip (servo holds f at steady state)
            d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            fF, fT, kp = force[k]
            for tips, f, jn in (((g['ff'], g['mf'], g['rf']), fF / 3.0, fj), ((g['th'],), fT, tj)):
                if not np.any(f): continue
                for gg in tips:
                    jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, d.geom_xpos[gg], m.geom_bodyid[gg])
                    for n in jn:
                        jid = m.joint(n).id; dq = float(jp[:, m.jnt_dofadr[jid]] @ f) / kp
                        qf[m.jnt_qposadr[jid] - fa] += dq
        out.append(qf); err.append(max(e1, e2))
    return np.array(out), np.array(err)


TOOLS = {'pen': dict(off=0.0, r=0.016), 'brush': dict(off=0.0, r=0.015), 'spatula': dict(off=-0.09, r=0.012)}


def _tool(task):
    m = task.model
    for b in TOOLS:
        try: m.body(b); return b
        except Exception: pass
    return None


def obj_of(task):
    tb = _tool(task)
    if tb is not None:   # tool-lift tasks (geo copy): tool body, yaw from its start quaternion
        import bench_tasks as T
        a = T._qpos_adr(task.model, tb); q = task.x_0[a + 3:a + 7]; return tb, float(2 * np.arctan2(q[3], q[0]))
    """(object joint name, yaw) of an Allegro lift task: the bar or the screwdriver (both lie along their yaw's y axis)."""
    if hasattr(task, 'sd_yaw'): return 'sdriver', float(task.sd_yaw)
    return 'cbar', float(task.bar_yaw)


def build_us(task, X, U, sq_extra=0.012, v_x=0.3, t_hold=0.3, z_clear=0.01, lift_corr=None, track_corr=None, ret_plan=False, fn_min=0.05, clear=0.003,
             side_delay=(0.0, 0.0), lift_delay=0.0, force_gain=0.0, sq_geo=0.002):
    import bench_tasks as T, handik as HK
    m = task.model; N = len(U); dt = float(m.opt.timestep); H_ = int(task.horizon)
    on, yaw = obj_of(task); a = T._qpos_adr(m, on); bxy = np.asarray(task.x_0[a:a + 2], float)
    ex = np.array([np.cos(yaw), np.sin(yaw)]); ey = np.array([-np.sin(yaw), np.cos(yaw)])
    if on in TOOLS: bxy = bxy + ey * TOOLS[on]['off']   # pinch plane through the handle centre
    off = np.asarray(getattr(task, 'u_offset', np.zeros(m.nu)), float); base = np.asarray(task.u_ref, float) + off
    w0 = base[:2]; along0 = float((w0 - bxy) @ ey)
    t_x = max(abs(along0) / v_x, abs(yaw) / 1.5, 0.3)
    T_tot = H_ * dt
    tipz = np.minimum(X[:, 3], X[:, 5]) - 0.012
    rb = TOOLS[on]['r'] if on in TOOLS else 0.015
    low = np.nonzero(tipz < 2 * rb + z_clear)[0]; k_desc = int(low[0]) if len(low) else N
    dt_a = (T_tot - t_hold) / N; t0 = max(0.0, t_x - k_desc * dt_a)
    if t0 > 0: dt_a = (T_tot - t_hold - t0) / N
    tk = t0 + dt_a * np.arange(N + 1)
    sq = np.zeros((N + 1, 2)); mF = U[:, 4:10].argmax(1); mT = U[:, 10:16].argmax(1)
    # squeeze only where the plan has a normal force; a zero-force contact step needs no interaction: hold the tip `clear`
    # off the surface there (negative inward offset), so servo overshoot cannot push a rolling object one-sidedly
    for k in range(N):
        if mF[k] == 0:
            v = sq_extra if -U[k, 0] > fn_min else -clear
            sq[k, 0] = v if sq[k, 0] == 0 else max(sq[k, 0], v); sq[k + 1, 0] = v if sq[k + 1, 0] == 0 else max(sq[k + 1, 0], v)
        if mT[k] == 1:
            v = sq_extra if U[k, 2] > fn_min else -clear
            sq[k, 1] = v if sq[k, 1] == 0 else max(sq[k, 1], v); sq[k + 1, 1] = v if sq[k + 1, 1] == 0 else max(sq[k + 1, 1], v)
    g = {f: HK.tip_geom(m, f) for f in ('ff', 'mf', 'rf', 'th')}
    force = None
    if force_gain > 0:   # geometric squeeze only to the surface (sq_geo); the grip force comes from J^T f / kp
        sq = np.where(sq > 0, sq_geo, sq)
        import tasks_tools_a as TA
        names_ = [m.actuator(i).name for i in range(m.nu)]; kp = float(m.actuator_gainprm[names_.index(TA.FINGER_ACTS[0]), 0])
        force = []
        for k in range(N + 1):
            u = U[min(k, N - 1)]   # plan forces ON the object, plane (y across, z up) -> wrist frame (x, z)
            fF = force_gain * np.array([u[0], 0.0, u[1]]) if sq[k, 0] > 0 else np.zeros(3)
            fT = force_gain * np.array([u[2], 0.0, u[3]]) if sq[k, 1] > 0 else np.zeros(3)
            force.append((fF, fT, kp))
    QF, ierr = _ik_targets(m, HK, g, X, sq, force=force)
    tq = np.r_[0.0, tk] if t0 > 0 else tk
    path = lambda v: np.concatenate([v[:1], v], 0) if t0 > 0 else v
    t = np.arange(H_) * dt + dt
    al = np.clip(t / t_x, 0, 1)
    names = [m.actuator(i).name for i in range(m.nu)]; col = {n: i for i, n in enumerate(names)}
    tgt = np.tile(base, (H_, 1))
    tw = t
    if lift_delay > 0:   # hold the wrist at its planned contact-time pose for lift_delay s (fingers keep closing), then resume the plan
        both = np.nonzero((-U[:, 0] > fn_min) & (U[:, 2] > fn_min))[0]; t_c = tk[both[0]] if len(both) else tk[-1]
        tw = np.where(t > t_c, np.maximum(t - lift_delay, t_c), t)
    wy = np.interp(tw, tq, path(X[:, 6] - X[0, 0])); wz = np.interp(tw, tq, path(X[:, 7]))
    W = bxy[None] + ex[None] * wy[:, None] + ey[None] * ((1 - al) * along0)[:, None]
    if lift_corr is not None:   # XFER-ilc: object final-position error added to the wrist over the lift (after the bar starts rising)
        kl = np.nonzero(np.diff(X[:, 1]) > 1e-4)[0]
        if len(kl):
            t_l0, t_l1 = tk[kl[0]], tk[kl[-1] + 1]
            ramp = np.clip((t - t_l0) / max(t_l1 - t_l0, 1e-6), 0, 1)
            W = W + ramp[:, None] * np.asarray(lift_corr[:2])[None]; wz = wz + ramp * lift_corr[2]
    tgt[:, col['a_wx']] = W[:, 0]; tgt[:, col['a_wy']] = W[:, 1]; tgt[:, col['a_wz']] = wz
    tgt[:, col['a_wrz']] = al * yaw; tgt[:, col['a_wrx']] = base[col['a_wrx']]; tgt[:, col['a_wry']] = base[col['a_wry']]
    import tasks_tools_a as TA
    QFt = np.stack([np.interp(t, tq, path(QF[:, i])) for i in range(16)], 1)
    for i, n in enumerate(TA.FINGER_ACTS): tgt[:, col[n]] = QFt[:, i]
    plan_tgt = tgt.copy()                                     # the intended actuated-joint trajectory (servo targets before inversion)
    if track_corr is not None: tgt = tgt + track_corr         # XFER-ilc tracking correction (wrist + free-phase fingers)
    for side, dly in enumerate(side_delay):                   # contact-arrival correction: delay one side's finger targets
        if dly != 0:   # > 0 delays, < 0 advances this side's finger targets
            cols = [col[n] for n in TA.FINGER_ACTS if (n[:2] == 'th') == (side == 1)]
            for c in cols: tgt[:, c] = np.interp(t - dly, t, tgt[:, c])
    us = np.clip(tgt - off, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
    info = dict(t0=t0, dt_a=dt_a, t_x=t_x, k_desc=k_desc, ik_err_max=float(ierr.max()))
    if ret_plan:
        # free (no-squeeze) mask per step: fingers are corrected only where no contact is planned
        sqt = np.interp(t, tq, path(np.maximum(sq[:, 0], sq[:, 1])))
        return us, info, plan_tgt, sqt <= 0          # fingers corrected on free / hover steps only
    return us, info


def arrival_steps(task, X, tol=5e-4):
    """First step at which the finger group (ff / mf / rf tips) and the thumb tip touch the object (geometric distance
    <= tol on the rollout states, native MuJoCo collision), or None."""
    import handik as HK, bench_tasks as T
    m = task.model; d = mujoco.MjData(m); on, _ = obj_of(task); ob = m.body(on).id
    obj_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == ob}
    tips = {f: HK.tip_geom(m, f) for f in ('ff', 'mf', 'rf', 'th')}
    obj_geoms = [g for g in obj_geoms if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_SPHERE or m.geom_size[g][0] > 0.005]
    first = {'F': None, 'T': None}; ft = np.zeros(6)
    for k in range(len(X)):
        d.qpos[:] = X[k, :m.nq]; mujoco.mj_kinematics(m, d)
        for f, g in tips.items():
            side = 'T' if f == 'th' else 'F'
            if first[side] is not None: continue
            dist = min(mujoco.mj_geomDistance(m, d, g, og, 0.05, ft) for og in obj_geoms)
            if dist <= tol: first[side] = k
        if first['F'] is not None and first['T'] is not None: break
    return first['F'], first['T']


LIFT_DELAY_STEP = float(os.environ.get('LIFT_DELAY_STEP', '0.2')); LIFT_DELAY_MAX = float(os.environ.get('LIFT_DELAY_MAX', '0.8'))


def arrival_ilc(task, X, U, sim, passes=3, tol_steps=1, **kw):
    """Contact-arrival correction on top of tracking ILC: roll out, find when each side first touches the object, advance
    the later side's finger targets by the gap (the planned lift timing is kept), repeat (<= passes)."""
    dt = float(task.model.opt.timestep); delay = [0.0, 0.0]; log = []; ld = 0.0
    us, info, Xs = track_ilc(task, X, U, sim, **kw)
    # planned contact time: first plan step where both sides carry a normal force
    fn_min = kw.get('fn_min', 0.05); both = np.nonzero((-U[:, 0] > fn_min) & (U[:, 2] > fn_min))[0]
    t_plan = info['t0'] + info['dt_a'] * (both[0] if len(both) else len(U))
    for p in range(passes):
        kF, kT = arrival_steps(task, Xs); log.append((kF, kT))
        if kF is None and kT is None:
            # neither side reaches the object (slow finger servos): hold the wrist at the grasp pose longer before the lift
            if ld >= LIFT_DELAY_MAX - 1e-9: break
            ld = min(ld + LIFT_DELAY_STEP, LIFT_DELAY_MAX)
            us, info, Xs = track_ilc(task, X, U, sim, side_delay=tuple(delay), lift_delay=ld, **kw); continue
        if kF is not None and kT is not None:
            if abs(kF - kT) <= tol_steps: break
            early = 0 if kF < kT else 1; gap = abs(kF - kT) * dt
        else:   # one side arrives and the object rolls / slides away before the other side arrives
            early = 0 if kF is not None else 1; k_e = kF if kF is not None else kT
            gap = max(t_plan - k_e * dt, 5 * dt)
        delay[1 - early] -= gap        # advance the LATE side (keeps the planned lift timing)
        us, info, Xs = track_ilc(task, X, U, sim, side_delay=tuple(delay), lift_delay=ld, **kw)
    kF, kT = arrival_steps(task, Xs); log.append((kF, kT))
    return us, dict(info, side_delay=delay, lift_delay=ld, arrivals=log), Xs


def actuated_q(task, X):
    """(H+1, nu) joint positions of each actuator's joint along a rollout."""
    m = task.model; idx = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
    return np.asarray(X)[:, idx]


def track_ilc(task, X, U, sim, passes=3, gain=1.0, **kw):
    """XFER-ilc (section 2.6): roll out, measure the actuated joints' tracking error against the intended trajectory (wrist
    always, fingers only on free steps), shift the targets, repeat. Returns (us, info, rollout)."""
    us, info, plan_tgt, free = build_us(task, X, U, ret_plan=True, **kw)
    corr = np.zeros_like(plan_tgt); Xs = np.asarray(sim(task, us))
    for p in range(passes):
        q = actuated_q(task, Xs)[1:]
        e = plan_tgt - q
        e[:, 6:] *= free[:, None]
        corr = corr + gain * e
        us, info, _, _ = build_us(task, X, U, ret_plan=True, track_corr=corr, **kw)
        Xs = np.asarray(sim(task, us))
    info = dict(info, track_passes=passes, track_err_wrist_mm=float(1e3 * np.abs((plan_tgt - actuated_q(task, Xs)[1:])[:, :3]).max()))
    return us, info, Xs


def fine_alg(name, k=2):
    """pace_tasks.fine_tc for the Allegro (DT / T_SEC) tasks: dt / k, same duration, contact time constant floored at 2 x base dt."""
    import bench_tasks as T, pace_tasks as PT
    base = T.TASKS[name]; tc = 2 * base.DT
    class _F(base):
        DT = base.DT / k
        def __init__(self, seed=0):
            super().__init__(seed)
            PT.tc_floor(self.model, tc)
            object.__setattr__(self, 'R', np.asarray(self.R, float) / k); object.__setattr__(self, 'Qf', np.asarray(self.Qf, float) * k)
    _F.__name__ = _F.__qualname__ = name + f'F{k}T'
    return T.register(_F)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='AllegroBBarLift20H'); ap.add_argument('--plans', required=True); ap.add_argument('--seeds', required=True)
    ap.add_argument('--law', default='honest', choices=['honest', 'base']); ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='AP0'); ap.add_argument('--save-us', default=''); ap.add_argument('--sq-extra', type=float, default=0.012)
    ap.add_argument('--top', type=int, default=8); ap.add_argument('--fine', type=int, default=2); ap.add_argument('--select', default='dt', choices=['dt', 'robust'], help='robust: every plan solving at dt is also rolled at dt/fine; keep the best max(dt, dt/fine) score')
    ap.add_argument('--ilc', type=int, default=0, help='XFER-ilc passes on the object final position (0 = off)')
    ap.add_argument('--track', type=int, default=0, help='XFER-ilc tracking passes (wrist + free-phase fingers; 0 = off)')
    ap.add_argument('--force-gain', type=float, default=1.0, help='force-based squeeze: finger targets offset by gain * J^T f_plan / kp (0 = old geometric sq_extra)')
    ap.add_argument('--arrival', type=int, default=0, help='contact-arrival correction passes on top of 3 tracking passes (0 = off)')
    a = ap.parse_args()
    if a.law == 'honest':
        import tgate_patch, truestep_patch
        tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
    import bench_tasks as T, mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, pace_tasks  # noqa
    import tool_tasks, clean_tasks  # noqa
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import geo_tasks  # noqa: F401  (pen dt-0.02 lift)
    from simtools import sim_true, metric
    rows = []
    for s in map(int, a.seeds.split(',')):
        f = a.plans.format(seed=s)
        if not os.path.exists(f): print('missing', f); continue
        z = np.load(f); task = T.TASKS[a.task](s); ad = T._qpos_adr(task.model, obj_of(task)[0]); best = None
        for i in range(min(a.top, len(z['X']))):
            t1 = time.time()
            if a.arrival:
                us, info, Xs = arrival_ilc(task, z['X'][i], z['U'][i], sim_true, passes=a.arrival, sq_extra=a.sq_extra, force_gain=a.force_gain)
            elif a.track:
                us, info, Xs = track_ilc(task, z['X'][i], z['U'][i], sim_true, passes=a.track, sq_extra=a.sq_extra, force_gain=a.force_gain)
            else:
                us, info = build_us(task, z['X'][i], z['U'][i], sq_extra=a.sq_extra, force_gain=a.force_gain); Xs = np.asarray(sim_true(task, us))
            met = [metric(task, x) for x in Xs]
            corr = np.zeros(3)
            for it in range(a.ilc):   # XFER-ilc passes (section 2.6): shift the lift by the bar's final position error
                if met[-1] < 0.01: break
                corr = corr + (np.asarray(task.x_goal[ad:ad + 3]) - Xs[-1, ad:ad + 3])
                if a.arrival: us2, info2, X2 = arrival_ilc(task, z['X'][i], z['U'][i], sim_true, passes=a.arrival, sq_extra=a.sq_extra, force_gain=a.force_gain, lift_corr=corr)
                elif a.track: us2, info2, X2 = track_ilc(task, z['X'][i], z['U'][i], sim_true, passes=a.track, sq_extra=a.sq_extra, force_gain=a.force_gain, lift_corr=corr)
                else:
                    us2, info2 = build_us(task, z['X'][i], z['U'][i], sq_extra=a.sq_extra, force_gain=a.force_gain, lift_corr=corr); X2 = np.asarray(sim_true(task, us2))
                m2 = [metric(task, x) for x in X2]
                if m2[-1] < met[-1]: us, info, Xs, met = us2, dict(info2, ilc=it + 1), X2, m2
            r = dict(label=a.label, task=a.task, seed=s, plan=i, law=a.law, final=met[-1], held5=max(met[-6:]), ok=met[-1] < 0.01,
                     bar_dz=float(Xs[-1, ad + 2] - task.x_0[ad + 2]), bar_dz_max=float((Xs[:, ad + 2] - task.x_0[ad + 2]).max()),
                     vmax=float(np.abs(Xs[:, task.model.nq:]).max()), sim_s=round(time.time() - t1, 2), **info)
            if a.select == 'robust' and a.fine and r['ok']:
                n = a.fine; fname = a.task + f'F{n}T'
                if fname not in T.TASKS: fine_alg(a.task, n)
                Xf = np.asarray(sim_true(T.TASKS[fname](s), np.repeat(us, n, 0)))[::n]; r['final_fine'] = float(metric(task, Xf[-1]))
            r['key'] = (max(r['final'], r.get('final_fine', r['final'])) if r['ok'] else 10 + r['final']) if a.select == 'robust' else r['final']
            rows.append(r); print(json.dumps(r), flush=True)
            if best is None or r['key'] < best[0]['key']: best = (r, us)
        if best is not None and a.save_us: np.savez(os.path.join(a.save_us, f'{a.label}_{a.task}_{s}.npz'), us=best[1])
        if best is not None and a.fine:
            n = a.fine; fname = a.task + f'F{n}T'
            if fname not in T.TASKS: fine_alg(a.task, n)
            tf = T.TASKS[fname](s); Xf = np.asarray(sim_true(tf, np.repeat(best[1], n, 0)))[::n]; mf = [metric(task, x) for x in Xf]
            r = dict(label=a.label + f'_dt/{n}', task=a.task, seed=s, plan=best[0]['plan'], law=a.law, final=mf[-1], held5=max(mf[-6:]),
                     ok=mf[-1] < 0.01, robust=bool(best[0]['ok'] and mf[-1] < 0.01))
            rows.append(r); print(json.dumps(r), flush=True)
    with open(a.out, 'a') as fh:
        for r in rows: fh.write(json.dumps(r, default=float) + '\n')


if __name__ == '__main__': main()
