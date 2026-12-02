"""XFER + P0 for pinch-lift plans -> GripperCubeLift* controls (HANDOFF_relax_round.md 2.6, E3).

Planar reduction (stated in results): the pinch plane is the world y-z plane through the cube (cube yaw 0 in the
Aligned task, wrist yaw 0, jaw axis = world y). The wrist's x travel to the cube's x is scheduled while the pads are
above the cube (a prefix is inserted if the plan descends earlier). Wrist y = midpoint of the pads, wrist z = zw.
Jaw targets = geometric half-opening minus the planned normal force / kp (+ SQ_EXTRA) on side-face contact steps.

Run from mujodico-main-dev/ with the mujodico venv:
  python <this> --task GripperCubeLiftAligned --plans 'results/e3/pl_s{seed}_rnd_plans.npz' --seeds 0,1 --law honest --out results/e3/p0.jsonl
--law honest: TGATE 0.5 mm in the true law only + TRUE_STEP=sap (the user's judge). --law base: unpatched.
--save-us DIR writes DIR/<label>_<task>_<seed>.npz (key us) for the polish (--from-us) and finejudge.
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

KP_JAW = 400.0
R_PAD = 0.006
PAD_D = 0.045
H_CUBE = 0.025


def build_us(task, X, U, dt_task, H_task, v_x=0.4, t_hold=0.3, sq_extra=0.002, lead=0.0, z_clear=0.008):
    """Abstract plan (X (N+1, 5): cy, cz, yL, yR, zw; U (N, 16)) -> controls (H, nu) in the task convention."""
    from bench_tasks import _qpos_adr
    m = task.model; N = len(U)
    X = np.asarray(X)
    if X.shape[1] == 9:   # M1b pinch_tilt: cube-frame pad points -> world pinch states (the tilt itself is not commanded)
        c, s = X[:, 2], X[:, 3]
        X = np.stack([X[:, 0], X[:, 1], X[:, 0] + c * X[:, 4] - s * X[:, 5], X[:, 0] + c * X[:, 6] - s * X[:, 7], X[:, 8]], 1)
    a = _qpos_adr(m, 'cubeA'); pa = np.asarray(task.x_0[a:a + 2], float)
    qa = task.x_0[a + 3:a + 7]; ya = 2 * np.arctan2(qa[3], qa[0]); ya -= np.round(ya / (np.pi / 2)) * (np.pi / 2)
    ex = np.array([np.cos(ya), np.sin(ya)]); ey = np.array([-np.sin(ya), np.cos(ya)])
    w0 = np.asarray(task.u_ref, float)[:2] + np.asarray(getattr(task, 'u_offset', np.zeros(m.nu)), float)[:2]
    xoff0 = float((w0 - pa) @ ex); xc = abs(xoff0)
    T_tot = H_task * dt_task
    t_x = max(abs(xc) / v_x, 0.2)
    # first knot where the pad point is below the cube top + clearance
    low = np.nonzero(X[:, 4] - PAD_D < 2 * H_CUBE + R_PAD + z_clear)[0]
    k_desc = int(low[0]) if len(low) else N
    dt_a = (T_tot - t_hold) / N
    t0 = max(0.0, t_x - k_desc * dt_a)
    if t0 > 0: dt_a = (T_tot - t_hold - t0) / N
    tk = t0 + dt_a * np.arange(N + 1)
    wy = 0.5 * (X[:, 2] + X[:, 3]) - float(X[0, 0]); zw = X[:, 4]    # plane coordinate relative to the cube start
    yc = 0.0
    qL = X[:, 2] + yc - wy - R_PAD; qR = wy - X[:, 3] - yc - R_PAD
    # squeeze on side-face contact steps (mode of step k applies at knots k and k+1)
    sqL = np.zeros(N + 1); sqR = np.zeros(N + 1)
    mL = U[:, 4:10].argmax(1); mR = U[:, 10:16].argmax(1)
    for k in range(N):
        if mL[k] == 0:   # left pad on the +y face: force on the cube along -y
            v = max(-U[k, 0], 0) / KP_JAW + sq_extra; sqL[k] = max(sqL[k], v); sqL[k + 1] = max(sqL[k + 1], v)
        if mR[k] == 1:
            v = max(U[k, 2], 0) / KP_JAW + sq_extra; sqR[k] = max(sqR[k], v); sqR[k + 1] = max(sqR[k + 1], v)
    tq = np.r_[0.0, tk] if t0 > 0 else tk
    def path(v, v0=None):
        return np.r_[v[0], v] if t0 > 0 else v
    t = np.arange(H_task) * dt_task + dt_task + lead          # target applied during step i should reach the pose at t_{i+1}
    names = [m.actuator(i).name for i in range(m.nu)]
    off = np.asarray(getattr(task, 'u_offset', np.zeros(m.nu)), float)
    tgt = np.tile(np.asarray(task.u_ref, float) + off, (H_task, 1))
    col = {n: i for i, n in enumerate(names)}
    al = np.clip(t / t_x, 0, 1); wyt = np.interp(t, tq, path(wy))
    W = pa[None] + ey[None] * wyt[:, None] + ex[None] * ((1 - al) * xoff0)[:, None]
    tgt[:, col['a_wx']] = W[:, 0]; tgt[:, col['a_wy']] = W[:, 1]
    if 'a_wrz' in col: tgt[:, col['a_wrz']] = al * ya
    tgt[:, col['a_wz']] = np.interp(t, tq, path(zw))
    tgt[:, col['a_grip']] = np.interp(t, tq, path(qL - sqL))
    if 'a_grip_r' in col: tgt[:, col['a_grip_r']] = np.interp(t, tq, path(qR - sqR))
    us = tgt - off
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    return np.clip(us, lo, hi), dict(t0=t0, dt_a=dt_a, t_x=t_x, k_desc=k_desc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='GripperCubeLiftAligned'); ap.add_argument('--plans', required=True)
    ap.add_argument('--seeds', required=True); ap.add_argument('--law', default='honest', choices=['honest', 'base'])
    ap.add_argument('--out', required=True); ap.add_argument('--label', default='P0'); ap.add_argument('--save-us', default='')
    ap.add_argument('--sq-extra', type=float, default=0.002); ap.add_argument('--lead', type=float, default=0.0)
    ap.add_argument('--fine', type=int, default=2, help='also roll the best plan at dt/n (0 = skip)')
    ap.add_argument('--top', type=int, default=4)
    a = ap.parse_args()
    if a.law == 'honest':
        import tgate_patch, truestep_patch
        tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
    import bench_tasks as T, pace_tasks
    from simtools import sim_true, metric
    rows = []
    for s in map(int, a.seeds.split(',')):
        f = a.plans.format(seed=s)
        if not os.path.exists(f): print('missing', f); continue
        z = np.load(f); task = T.TASKS[a.task](s)
        best = None
        for i in range(min(a.top, len(z['X']))):
            t1 = time.time()
            us, info = build_us(task, z['X'][i], z['U'][i], task.model.opt.timestep, task.horizon, sq_extra=a.sq_extra, lead=a.lead)
            Xs = np.asarray(sim_true(task, us))
            met = [metric(task, x) for x in Xs]
            from bench_tasks import _qpos_adr
            ad = _qpos_adr(task.model, 'cubeA')
            r = dict(label=a.label, task=a.task, seed=s, plan=i, law=a.law, plan_cost=float(z['cost'][i]) if 'cost' in z.files else None,
                     final=met[-1], held5=max(met[-6:]), ok=met[-1] < 0.01, cube_dz=float(Xs[-1, ad + 2] - task.x_0[ad + 2]),
                     cube_dz_max=float((Xs[:, ad + 2] - task.x_0[ad + 2]).max()), cube_dy=float(Xs[-1, ad + 1] - task.x_0[ad + 1]),
                     sim_s=round(time.time() - t1, 2), **info)
            rows.append(r); print(json.dumps(r), flush=True)
            if a.save_us:
                os.makedirs(a.save_us, exist_ok=True)
                np.savez(os.path.join(a.save_us, f'{a.label}p{i}_{a.task}_{s}.npz'), us=us)
            if best is None or r['final'] < best[0]['final']: best = (r, us)
        if best is not None and a.save_us:
            np.savez(os.path.join(a.save_us, f'{a.label}_{a.task}_{s}.npz'), us=best[1])
        if best is not None and a.fine:
            n = a.fine; fname = a.task + f'F{n}T'
            if fname not in T.TASKS: pace_tasks.fine_tc(a.task, n)
            tf = T.TASKS[fname](s)
            Xf = np.asarray(sim_true(tf, np.repeat(best[1], n, 0)))[::n]
            mf = [metric(task, x) for x in Xf]
            r = dict(label=a.label + f'_dt/{n}', task=a.task, seed=s, plan=best[0]['plan'], law=a.law, final=mf[-1], held5=max(mf[-6:]),
                     ok=mf[-1] < 0.01, robust=bool(best[0]['ok'] and mf[-1] < 0.01))
            rows.append(r); print(json.dumps(r), flush=True)
    with open(a.out, 'a') as fh:
        for r in rows: fh.write(json.dumps(r, default=float) + '\n')
    ok = sum(1 for r in rows if r.get('plan') is not None and r['label'] == a.label and r['ok'])
    print('plans ok', ok, '/', sum(1 for r in rows if r['label'] == a.label))


if __name__ == '__main__': main()
