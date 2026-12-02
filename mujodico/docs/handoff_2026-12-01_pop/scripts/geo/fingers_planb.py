"""E6 (HANDOFF_geometry_scaling.md): contact anywhere on the robot, Plan B on FingersSphere2d* (mujodico venv).

Slots = the four finger LINKS (capsules), not points. Patches = arcs of the ball (ball frame), contact point on the real
surface (r 0.08) for torque arms, the link axis at the inflated radius (0.08 + 0.03).
 1. REACH: sampled finger kinematics (joint grid) -> per link the world angles where its capsule can touch the ball and the
    time to get there from x0 at the joint speed bound (velocity servo ctrlrange 1 rad/s). Patch j of the rotating ball is
    admissible for link i at step k iff its world angle (alpha_j + theta_k) is in link i's reach set by time t_k.
 2. ORACLE: SA-1 conditional-balance LP (wrench_lp_sa1) in the ball frame with torque rows; required wrench = rotation
    damping x the nominal angular velocity (straight rotation start -> goal), zero force (hold the ball); friction 0.2 /
    (1 + margin); two links cannot share a patch. Prior = activities, 20% reach-admissible uniform mix (sa1m).
 3. RND: per-link FFBS over {patch_0..P-1, free} with stick / release / make-contact moves, legal only where admissible.
 4. MFX (B3): plain wrench LP with the sampled assignment -> slack; keep the best `top` candidates.
 5. KSEED: per step, IK on the 4 finger joints (scipy least squares, joint limits): contact links put their capsule axis
    on the patch point (delta into the ball), free links keep clearance; controls = (q_k+1 - q_k)/dt_a + J^T F / kv.
 6. P0 under the base law (old 2D task), metric = simtools.metric; best per seed saved for --from-us polish.

  python fingers_planb.py --task FingersSphere2dRandomizedHard --seeds 0-23 --label F6 --out results/geo/p0_f6.jsonl --save-us results/geo/us
"""
import os, sys, json, time, argparse
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
H = 'mujodico/docs'
for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts',
           'handoff_2026-11-14/followup/scripts', 'handoff_2026-11-25_mech/scripts'):
    sys.path.insert(0, os.path.join(H, dd))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from wrench_lp import wrench_lp_sa1, wrench_lp

LINKS = ['left_link1', 'left_link2', 'right_link1', 'right_link2']
R_BALL, R_LINK = 0.08, 0.03


class Fingers:
    def __init__(self, task):
        import mujoco
        self.mj = mujoco; self.m = task.model; self.d = mujoco.MjData(self.m); self.task = task
        m = self.m
        self.geoms = [next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id) for b in LINKS]
        self.jnt = [m.joint(n).id for n in ('left_joint1', 'left_joint2', 'right_joint1', 'right_joint2')]
        self.qadr = [m.jnt_qposadr[j] for j in self.jnt]; self.dadr = [m.jnt_dofadr[j] for j in self.jnt]
        self.lo = np.array([m.jnt_range[j, 0] for j in self.jnt]); self.hi = np.array([m.jnt_range[j, 1] for j in self.jnt])
        self.oadr = m.jnt_qposadr[m.joint('object_translate_x').id]
        self.kv = np.array([m.actuator_gainprm[i, 0] for i in range(m.nu)])

    def fk(self, q, ball=(0.0, 0.25, 0.0)):
        d = self.d; d.qpos[:] = np.asarray(self.task.x_0)[:self.m.nq]; d.qpos[self.qadr] = q
        d.qpos[self.oadr:self.oadr + 3] = ball; self.mj.mj_kinematics(self.m, d); self.mj.mj_comPos(self.m, d)

    def segment(self, i):
        g = self.geoms[i]; c = np.array(self.d.geom_xpos[g]); R = np.array(self.d.geom_xmat[g]).reshape(3, 3)
        hl = self.m.geom_size[g][1]; return c - R[:, 2] * hl, c + R[:, 2] * hl

    def closest(self, i, p):
        a, b = self.segment(i); ab = b - a; s = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        return a + s * ab

    def jac_point(self, i, p):
        Jp = np.zeros((3, self.m.nv)); Jr = np.zeros((3, self.m.nv))
        self.mj.mj_jac(self.m, self.d, Jp, Jr, p, self.m.geom_bodyid[self.geoms[i]]); return Jp[:, self.dadr]


def reach_sets(F, q0, n=61, tol=0.006):
    """per link: array of (world angle, time) where the capsule can touch the ball (ball at its start position); each
    finger depends only on its own two joints, so a 2D grid per finger suffices."""
    c0 = np.array([0.0, 0.25, 0.0]); out = [[] for _ in LINKS]
    for fg, (j1, j2) in enumerate(((0, 1), (2, 3))):
        for a1 in np.linspace(F.lo[j1], F.hi[j1], n):
            for a2 in np.linspace(F.lo[j2], F.hi[j2], n):
                q = q0.copy(); q[j1] = a1; q[j2] = a2; F.fk(q)
                for i in (2 * fg, 2 * fg + 1):
                    cp = F.closest(i, c0); dd = np.linalg.norm((cp - c0)[:2])
                    if abs(dd - (R_BALL + R_LINK)) < tol:
                        out[i].append((np.arctan2(cp[1] - c0[1], cp[0] - c0[0]), float(max(abs(a1 - q0[j1]), abs(a2 - q0[j2]))) if i == 2 * fg + 1 else abs(a1 - q0[j1])))
    return [np.array(v) if v else np.zeros((0, 2)) for v in out]


def admissible(RS, alphas, half, thetas, tk, vmax=1.0):
    """forbid[k, i, j]: patch j (ball angle alpha_j) not reachable by link i at step k."""
    N = len(tk) - 1; S = len(RS); P = len(alphas); forbid = np.ones((N, S, P), bool)
    for k in range(N):
        for i in range(S):
            if len(RS[i]) == 0: continue
            ang, tt = RS[i][:, 0], RS[i][:, 1] / vmax
            for j in range(P):
                for kk in (k, k + 1):
                    w = alphas[j] + thetas[kk]; dang = np.abs((ang - w + np.pi) % (2 * np.pi) - np.pi)
                    ok = np.any((dang <= half) & (tt <= tk[kk] + 1e-9))
                    if not ok: break
                else: forbid[k, i, j] = False
    return forbid


def oracle(task, N, P=12, margin=0.3, mix=0.2, gamma=0.1, fmax=5.0, RS=None, F=None):
    m = task.model; q0 = np.asarray(task.x_0)[F.qadr]
    th0 = float(task.x_0[F.oadr + 2]); thg = float(task.x_goal[F.oadr + 2])
    T = task.horizon * m.opt.timestep; tk = np.linspace(0, T, N + 1); thetas = th0 + (thg - th0) * np.arange(N + 1) / N
    alphas = 2 * np.pi * (np.arange(P) + 0.5) / P; half = np.pi / P
    forbid = admissible(RS, alphas, half, thetas, tk)
    mu = 0.2 / (1 + margin); dampr = float(m.dof_damping[m.jnt_dofadr[m.joint('object_rotate').id]])
    omega = (thg - th0) / T; wreq = np.array([0.0, 0.0, dampr * omega])
    patches = [dict(c=R_BALL * np.array([np.cos(a), np.sin(a)]), n=np.array([np.cos(a), np.sin(a)]),
                    T=np.array([[-np.sin(a)], [np.cos(a)]])) for a in alphas]
    excl = [((i, j), (i2, j)) for j in range(P) for i in range(4) for i2 in range(i + 1, 4)]
    r = wrench_lp_sa1(patches, [dict(start=None)] * 4, [False] * N, np.zeros(2), mu, N, f_ref=fmax, gamma=gamma,
                      exclusions=excl, torque=True, forbid=forbid, fmax=fmax, wreq=wreq)
    if r['status'] != 'ok': return None
    a = r['a']; Pr = np.zeros((N, 4, P + 1))
    for k in range(N):
        for i in range(4):
            col = np.r_[np.clip(a[k, i], 0, 1), max(0.0, 1 - a[k, i].sum())]; col /= max(col.sum(), 1e-12)
            adm = np.r_[~forbid[k, i], True].astype(float)
            Pr[k, i] = (1 - mix) * col + mix * adm / adm.sum()
            Pr[k, i, :P] *= ~forbid[k, i]; Pr[k, i] /= Pr[k, i].sum()
    return dict(prior=Pr, forbid=forbid, alphas=alphas, thetas=thetas, tk=tk, patches=patches, mu=mu, wreq=wreq, lp=r, excl=excl,
                fmax=fmax)


def sample(O, rng, K=32, eps=0.1, temps=(1.0, 2.0)):
    """per link FFBS over {patch_j, free}: moves = stay, release (contact -> free), make contact (free -> admissible j)."""
    Pr = O['prior']; N, S, M = Pr.shape; P = M - 1
    A = np.zeros((M, M)); A[P, :] = eps; A[:, P] = eps; np.fill_diagonal(A, 1.0)
    out = []; seen = set()
    for t in range(50 * K):
        temp = temps[t % len(temps)]; cand = np.zeros((N, S), int)
        for i in range(S):
            Q = np.clip(Pr[:, i], 1e-12, None) ** (1 / temp); al = np.zeros((N, M)); al[0] = Q[0] * np.r_[np.zeros(P), 1.0] + Q[0] * 0
            al[0] = Q[0]; al[0] /= al[0].sum()
            for k in range(1, N): v = (al[k - 1] @ A) * Q[k]; al[k] = v / v.sum()
            seq = np.zeros(N, int); seq[-1] = rng.choice(M, p=al[-1])
            for k in range(N - 2, -1, -1): w = al[k] * A[:, seq[k + 1]]; seq[k] = rng.choice(M, p=w / w.sum())
            cand[:, i] = seq
        key = cand.tobytes()
        if key in seen: continue
        seen.add(key); out.append(cand)
        if len(out) >= K: break
    return out


def mfx(O, cand):
    """B3: plain wrench LP with the assignment fixed; returns total slack (lower = better)."""
    N, S = cand.shape; P = len(O['patches']); forbid = np.ones((N, S, P), bool)
    for k in range(N):
        for i in range(S):
            if cand[k, i] < P: forbid[k, i, cand[k, i]] = False
    for (i, j), (i2, j2) in O['excl']:
        pass
    r = wrench_lp(O['patches'], [dict(start=None)] * S, [False] * N, np.zeros(2), O['mu'], N, 0.03, f_ref=O['fmax'], gamma=0.0, rho_e=100.,
                  torque=True, forbid=forbid, fmax=O['fmax'], wreq=O['wreq'], exclusions=O['excl'])
    return r, (float(r['slack'][-max(1, N // 2):].sum()) if r['status'] == 'ok' else np.inf)


def kseed_fingers(task, F, O, cand, r, delta=0.002, clear=0.01):
    from scipy.optimize import least_squares
    m = task.model; N = cand.shape[0]; P = len(O['patches']); q = np.asarray(task.x_0)[F.qadr].copy()
    c0 = np.array([0.0, 0.25, 0.0]); Q = [q.copy()]; tauFF = np.zeros((N, 4))
    for k in range(N):
        th = O['thetas'][k + 1]; ball = (0.0, 0.25, th)
        tg = {}
        for i in range(4):
            j = cand[k, i]
            if j < P:
                w = O['alphas'][j] + th; tg[i] = c0 + (R_BALL + R_LINK - delta) * np.array([np.cos(w), np.sin(w), 0.0])
        qp = Q[-1]
        def res(x):
            F.fk(x, ball); out = []
            for i in range(4):
                if i in tg: out += list((F.closest(i, tg[i]) - tg[i])[:2] * 10)
                else:
                    cp = F.closest(i, c0); dd = np.linalg.norm((cp - c0)[:2]); out.append(10 * max(0.0, R_BALL + R_LINK + clear - dd))
            return np.r_[out, 0.3 * (x - qp)]
        x0 = np.clip(qp, F.lo + 1e-6, F.hi - 1e-6)
        sol = least_squares(res, x0, bounds=(F.lo, F.hi), xtol=1e-10, ftol=1e-12, max_nfev=200)
        qn = sol.x; Q.append(qn)
        F.fk(qn, ball)
        for i in range(4):
            j = cand[k, i]
            if j < P:
                ph = O['alphas'][j] + th; n = np.array([np.cos(ph), np.sin(ph)]); t = np.array([-np.sin(ph), np.cos(ph)])
                f = -r['fn'][k, i, j] * n + t * r['ft'][k, i, j, 0]          # ball frame == world up to rotation th
                Fw = np.r_[f, 0.0]; cp = F.closest(i, tg[i])
                tauFF[k] += F.jac_point(i, cp).T @ Fw
    Q = np.array(Q); dt_a = O['tk'][1] - O['tk'][0]; dt = m.opt.timestep; H = task.horizon; spk = int(round(dt_a / dt))
    us = np.zeros((H, m.nu))
    for k in range(N):
        v = (Q[k + 1] - Q[k]) / dt_a + tauFF[k] / F.kv
        us[k * spk:(k + 1) * spk] = v
    return np.clip(us, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]), Q


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', default='FingersSphere2dRandomizedHard'); ap.add_argument('--seeds', required=True)
    ap.add_argument('--N', type=int, default=10); ap.add_argument('--P', type=int, default=12); ap.add_argument('--K', type=int, default=32)
    ap.add_argument('--top', type=int, default=8); ap.add_argument('--mix', type=float, default=0.2); ap.add_argument('--prior', default='lp')
    ap.add_argument('--label', default='F6'); ap.add_argument('--out', required=True); ap.add_argument('--save-us', default='')
    a = ap.parse_args()
    import bench_tasks as T  # noqa  (registers extra tasks)
    try:
        import hard_tasks  # noqa: F401
    except Exception: pass
    from simtools import sim_true, metric
    TT = dict(T.TASKS)
    from mujodico.examples import benchmark_ippas as BI
    TT.update(getattr(BI, '_EXTRA_TASKS', {}))
    import mujodico.examples.tasks as MT
    for nm in dir(MT):
        if nm.startswith('Fingers'): TT.setdefault(nm, getattr(MT, nm))
    lo, hi = map(int, a.seeds.split('-')); RS = None
    for s in range(lo, hi + 1):
        t0 = time.time(); task = TT[a.task](s); F = Fingers(task); q0 = np.asarray(task.x_0)[F.qadr]
        if RS is None: RS = reach_sets(F, q0)                 # x0 is seed-independent for the fingers family
        O = oracle(task, a.N, a.P, mix=a.mix, RS=RS, F=F)
        if O is None: print('LP failed', s); continue
        if a.prior == 'uniform':
            adm = np.concatenate([~O['forbid'], np.ones(O['forbid'].shape[:2] + (1,), bool)], -1).astype(float)
            O['prior'] = adm / adm.sum(-1, keepdims=True)
        t_or = time.time() - t0
        rng = np.random.default_rng(0); C = sample(O, rng, a.K)
        scored = sorted(((mfx(O, c), c) for c in C), key=lambda z: z[0][1])
        rows = []; best = None
        for rank, ((r, sl), c) in enumerate(scored[:a.top]):
            if r['status'] != 'ok': continue
            us, Q = kseed_fingers(task, F, O, c, r)
            Xs = np.asarray(sim_true(task, us)); met = [metric(task, x) for x in Xs]
            used = sorted({LINKS[i] for i in range(4) if (c[:, i] < a.P).any()})
            row = dict(label=a.label, task=a.task, seed=s, plan=rank, slack=sl, final=met[-1], ok=met[-1] < 0.01, links=used,
                       ball_th=float(Xs[-1, F.oadr + 2]), goal_th=float(task.x_goal[F.oadr + 2]), t_oracle=round(t_or, 2), t=round(time.time() - t0, 1))
            rows.append(row); print(json.dumps(row), flush=True)
            if best is None or row['final'] < best[0]['final']: best = (row, us)
        if best is not None and a.save_us:
            os.makedirs(a.save_us, exist_ok=True); np.savez(os.path.join(a.save_us, f'{a.label}_{a.task}_{s}.npz'), us=best[1])
        with open(a.out, 'a') as fh:
            for r_ in rows: fh.write(json.dumps(r_, default=float) + '\n')


if __name__ == '__main__': main()
