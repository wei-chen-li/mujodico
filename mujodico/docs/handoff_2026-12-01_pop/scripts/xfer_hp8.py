"""HP8 copy of xfer_pusht.py (E1) generalized to PushT2d (H 100) and PushBox2d (box 0.15 x 0.08, H 80): object geometry
by --task, horizon = task.horizon, free modes = modes >= number of contact faces.

XFER + P0 for push-T (E1): abstract A-T plans (pop_round *_plans.npz) -> pusher velocity commands us[140, 2].

Per plan: body-frame pusher path (straight within a step; around the T inflated by r + margin when the straight segment
cuts it, via a visibility graph over offset corner nodes), T pose interpolated over the step; a routed step whose mode
is a contact first routes (T static, no force) and then pushes for dt. Desired world pusher path w_d(t) + world force
feedforward. Commands come from a closed-loop tracker run under the TRUE law (u = v_ff + F_ff / kv + K (w_d - w),
clipped to +-0.5), recorded as open-loop us; so P0 (true-law rollout of us) is that same simulation.
Selection (R2P rule): the plan with the best P0 true goal among the top plans of a seed -> <out>/us_{seed}.npz.

  python xfer_pusht.py --task PushT2dHard --seeds 0:30 --rnd results/e1/rnd/s{seed}_plans.npz --out results/e1/xfer
"""
import os, sys, json, time, argparse, heapq
import numpy as np
H22 = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-22/scripts'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H22, HERE]

R_P = 0.03; KV = 10.0; UMAX = 0.5; DTS = 0.05
BOXES_T = [((0.0, 0.06), (0.12, 0.03)), ((0.0, -0.06), (0.03, 0.09))]   # (centre, half sizes) of bar, stem (body frame)
BOXES_B = [((0.0, 0.0), (0.15, 0.08))]                                 # PushBox2d object_geom
BOXES = BOXES_T; NF = 8   # set per task in main()


def sd_T(q):
    """signed distance from body point(s) q [..., 2] to the T (union of the two boxes)."""
    q = np.asarray(q, float); out = None
    for c, h in BOXES:
        d = np.abs(q - np.asarray(c)) - np.asarray(h)
        s = np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)
        out = s if out is None else np.minimum(out, s)
    return out


def seg_ok(a, b, clr):
    n = max(2, int(np.linalg.norm(b - a) / 0.002) + 2)
    t = np.linspace(0, 1, n)[:, None]
    return bool((sd_T(a + t * (b - a)) >= clr).all())


def nodes(m):
    d = R_P + m; out = []
    for (cx, cy), (hx, hy) in BOXES:
        for sx in (-1, 1):
            for sy in (-1, 1):
                p = np.array([cx + sx * (hx + d), cy + sy * (hy + d)])
                if sd_T(p) >= R_P + 0.5 * m: out.append(p)
    if BOXES is BOXES_T:
        for sx in (-1, 1):   # concave corners under the bar
            out.append(np.array([sx * (0.03 + d), 0.03 - d]))
    return [p for p in out if sd_T(p) >= R_P + 0.5 * m]


def route(a, b, m=0.008):
    """shortest body-frame path a -> b around the T (inflated by r): list of points incl. a, b."""
    clr = R_P - 1e-3
    if seg_ok(a, b, clr): return [a, b]
    V = [a, b] + nodes(m); n = len(V)
    dist = [np.inf] * n; prev = [-1] * n; dist[0] = 0.; pq = [(0., 0)]
    while pq:
        dd, i = heapq.heappop(pq)
        if dd > dist[i]: continue
        if i == 1: break
        for j in range(n):
            if j == i: continue
            w = np.linalg.norm(V[j] - V[i])
            if dd + w < dist[j] and seg_ok(V[i], V[j], clr):
                dist[j] = dd + w; prev[j] = i; heapq.heappush(pq, (dist[j], j))
    if not np.isfinite(dist[1]): return [a, b]
    path = [1]
    while path[-1] != 0: path.append(prev[path[-1]])
    return [V[i] for i in path[::-1]]


def polyline_at(P, s):
    """point at arc-length fraction s in [0, 1] of polyline P."""
    seg = [np.linalg.norm(P[i + 1] - P[i]) for i in range(len(P) - 1)]; L = sum(seg)
    if L < 1e-12: return P[0]
    t = s * L
    for i, l in enumerate(seg):
        if t <= l or i == len(seg) - 1: return P[i] + (P[i + 1] - P[i]) * (min(t, l) / max(l, 1e-12))
        t -= l


def schedule(X, U, dt, v_route=0.4):
    """-> list of segments (t0, t1, pose0, pose1, body polyline, F_world) covering the plan."""
    modes = U[:, 4:].argmax(1)   # 0..NF-1 contact faces; >= NF free cells
    th = np.unwrap(np.arctan2(X[:, 1], X[:, 0]))
    segs = []; t = 0.
    for k in range(len(U)):
        pa, pb = X[k, 4:6], X[k + 1, 4:6]
        pose0 = (X[k, 2], X[k, 3], th[k]); pose1 = (X[k + 1, 2], X[k + 1, 3], th[k + 1])
        F = U[k, 2:4].copy()
        if modes[k] >= NF: F = np.zeros(2)
        Fw = F                       # BODY-frame force (rotated by the plan or the simulated pose in desired / track)
        P = route(pa, pb)
        if len(P) == 2:
            segs.append((t, t + dt, pose0, pose1, P, Fw)); t += dt
        elif modes[k] >= NF:
            L = sum(np.linalg.norm(P[i + 1] - P[i]) for i in range(len(P) - 1))
            T = max(dt, L / v_route); segs.append((t, t + T, pose0, pose1, P, Fw)); t += T
        else:   # route with the T at its step-start pose, then push for dt
            L = sum(np.linalg.norm(P[i + 1] - P[i]) for i in range(len(P) - 1))
            T = L / v_route; segs.append((t, t + T, pose0, pose0, P, np.zeros(2))); t += T
            segs.append((t, t + dt, pose0, pose1, [pb, pb], Fw)); t += dt
    return segs


def _w(pose, p):
    x, y, th = pose; c, sn = np.cos(th), np.sin(th)
    return np.array([x + c * p[0] - sn * p[1], y + sn * p[0] + c * p[1]])


def _rot(th, F): c, sn = np.cos(th), np.sin(th); return np.array([c * F[0] - sn * F[1], sn * F[0] + c * F[1]])


def desired(segs, t):
    """-> (planned world pusher point, planned world force, body point p, body force, plan pose, active)"""
    for (t0, t1, a, b, P, Fb) in segs:
        if t <= t1:
            s = 0. if t1 - t0 < 1e-12 else min(max((t - t0) / (t1 - t0), 0.), 1.)
            pose = tuple(a[i] + s * (b[i] - a[i]) for i in range(3)); p = polyline_at(P, s)
            return _w(pose, p), _rot(a[2], Fb), p, Fb, pose, True
    t0, t1, a, b, P, Fb = segs[-1]; p = P[-1]
    return _w(b, p), np.zeros(2), p, np.zeros(2), b, False


class TrueLaw:
    def __init__(self, task):
        import jax, jax.numpy as jp
        jax.config.update('jax_enable_x64', True)   # as the judge (lfddp_v via reloc_lms); f32 tracking diverged on 2/30 knife-edge seeds
        from mujodico.examples.methods import IppasLiftedMultipleShooting
        self.truem = IppasLiftedMultipleShooting(task)
        ts = self.truem.transcription.true_step
        self.step = jax.jit(lambda x, u: ts(x, u, jp.asarray(0.0))[0])
        self.jp = jp

    def rollout(self, x0, us):
        xs, _ = self.truem.rollout(np.asarray(x0), np.asarray(us), 0.0)
        return xs


def track(law, task, segs, K=10.0, H=140, frame='body'):
    """world: track the planned world pusher path (+ planned world force). body: track the planned BODY-frame pusher
    point on the SIMULATED T (pose extrapolated one step with its velocity), deadbeat, + body force rotated by the
    simulated yaw. err = |pusher - planned body point on the simulated T| (body) or |pusher - planned world point|."""
    x = np.asarray(task.x_0, float); us = np.zeros((H, 2)); err = []; xs = [x]
    for j in range(H):
        wd, Fw, p, Fb, _, act = desired(segs, j * DTS); wd1, _, p1, _, _, _ = desired(segs, (j + 1) * DTS)
        w = x[0:2]
        if frame == 'world':
            err.append(np.linalg.norm(wd - w) if act else np.nan)
            u = (wd1 - wd) / DTS + Fw / KV + K * (wd - w)
        else:
            pose = x[2:5]; err.append(np.linalg.norm(_w(pose, p) - w) if act else np.nan)
            pred = pose + DTS * x[7:10]
            u = (_w(pred, p1) - w) / DTS + _rot(pose[2], Fb) / KV
        u = np.clip(u, -UMAX, UMAX); us[j] = u
        x = np.asarray(law.step(law.jp.asarray(x), law.jp.asarray(u))); xs.append(x)
    return us, np.asarray(xs), np.asarray(err)


def goal(task, x):
    Q = np.asarray(getattr(task, 'metric_Q', task.Q)); e = x - np.asarray(task.x_goal)
    return float(e @ Q @ e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='PushT2dHard'); ap.add_argument('--seeds', default='0:30')
    ap.add_argument('--rnd', required=True, help='plans npz pattern with {seed}'); ap.add_argument('--out', required=True)
    ap.add_argument('--dt', type=float, default=0.25); ap.add_argument('--K', type=float, default=10.0)
    ap.add_argument('--top', type=int, default=4); ap.add_argument('--frame', default='body', choices=['body', 'world'])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from mujodico.examples.benchmark_ippas import make_task
    import extra_tasks  # noqa
    global BOXES, NF
    BOXES, NF = (BOXES_B, 4) if a.task == 'PushBox2d' else (BOXES_T, 8)
    s0, s1 = (int(v) for v in a.seeds.split(':')); law = None; rows = []
    for seed in range(s0, s1):
        task = make_task(a.task, seed)
        yw = 2.6 if a.task.startswith('PushT2dHard') else 1.0
        kw = np.random.default_rng(seed).uniform([0.1, 0.05, -yw], [0.3, 0.25, yw])
        assert np.allclose(np.asarray(task.x_0)[2:5], kw), 'seed map'
        H = int(task.horizon)
        t0 = time.perf_counter()
        if law is None: law = TrueLaw(task)
        fn = a.rnd.format(seed=seed)
        if not os.path.exists(fn):
            rows.append(dict(seed=seed, error='no plans')); print(json.dumps(rows[-1]), flush=True); continue
        z = np.load(fn); best = None; cand = []
        for i in range(min(a.top, len(z['X']))):
            X, U = z['X'][i], z['U'][i]
            segs = schedule(X, U, a.dt)
            us, xs, err = track(law, task, segs, a.K, H=H, frame=a.frame)
            T_end = segs[-1][1]
            jN = min(int(round(T_end / DTS)), H)
            th = np.unwrap(np.arctan2(X[:, 1], X[:, 0]))
            pose_err = float(np.linalg.norm(xs[jN, 2:4] - X[-1, 2:4])); yaw_err = float(abs(xs[jN, 4] - th[-1]))
            r = dict(i=i, plan_cost=float(z['cost'][i]), plan_goal=float(5 * (X[-1, 2] ** 2 + X[-1, 3] ** 2) + float(np.asarray(task.Q)[4, 4]) * th[-1] ** 2),
                     p0_goal=goal(task, xs[-1]), track_rms=float(np.sqrt(np.nanmean(err ** 2))), track_max=float(np.nanmax(err)),
                     T_plan=round(T_end, 3), end_pos_err=pose_err, end_yaw_err=yaw_err,
                     n_route=sum(len(sg[4]) > 2 for sg in segs))
            cand.append(r)
            if best is None or r['p0_goal'] < best[0]['p0_goal']: best = (r, us)
        r, us = best
        np.savez(f'{a.out}/us_{seed}.npz', us=us)
        # consistency: open-loop true rollout of the recorded us reproduces the tracked P0
        xs2 = law.rollout(task.x_0, us); r_ol = goal(task, xs2[-1])
        row = dict(seed=seed, best=r, cands=cand, p0_goal_openloop=r_ol, p0_ok=bool(r_ol < 0.01), xfer_s=time.perf_counter() - t0)
        rows.append(row); print(json.dumps(row), flush=True)
    with open(f'{a.out}/xfer.jsonl', 'a') as f:
        for r in rows: f.write(json.dumps(r) + '\n')


if __name__ == '__main__': main()
