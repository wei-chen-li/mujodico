"""A5 + A6 (HANDOFF_auto_geometry.md): from the LP prior to simulated controls, built from the MuJoCo model and the task.

A5  sample per-slot contact sequences over {regions, free} from the LP prior (Markov moves: stay / release / make contact,
    contact only where the slot can reach); score each by the mode-fixed wrench LP (slack); for the best, whole-robot IK at
    every knot (all robot joints; assigned slots put their core at contact point + radius x normal; slots sharing a region
    get spread-out member patches; free slots keep `CLEAR` from the object; every robot collision geom that can touch the
    environment stays out of it; regularized toward the previous knot).
A6  controls = joint targets interpolated between knots (+ J^T f / gain feed-forward from the mode-fixed LP forces on
    contact knots) minus the task's actuator offset; arrival rule (if a planned contact has not happened when the object
    should start moving, hold the object-moving part of the timeline longer, +0.2 s per pass up to 0.8 s); tracking ILC on
    joints not in the chain of a slot in contact; rollout under the honest law; robust selection at dt and dt/2.

  python plan.py <TaskName[:seed]> [--K 12] [--cand 24] [--top 4]
"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'geo')]
import numpy as np
import mujoco
from scene import Scene, load_task, quat_mat, sdf_world
from kin import Kin, slot_core
import lp as L

CLEAR = 0.008       # free-slot clearance from the object (m)
FF_SCALE = float(os.environ.get('AUTO_FF', '1'))   # force feed-forward scale (setting; 1 = J^T f / kp)
SQ_GEO = float(os.environ.get('SQ_GEO', '0.006'))      # contact target this far inside the surface (the force comes from the feed-forward)
RES_DIR = 'mujodico/docs/handoff_2026-12-01_pop/results/auto'


# ----------------------------------------------------------------------------------------------------------------- A5
def sample_sequences(prior, reach, rng, K=24, eps=0.1, temps=(1.0, 2.0)):
    """prior (N, S, P) region activities; reach (S, P) earliest steps. Per slot FFBS over P regions + free."""
    N, Sn, Pn = prior.shape; M = Pn + 1
    A = np.eye(M); A[Pn, :] = eps; A[:, Pn] = eps; A[Pn, Pn] = 1.0
    out, seen = [], set()
    for t in range(60 * K):
        temp = temps[t % len(temps)]; cand = np.zeros((N, Sn), int)
        for i in range(Sn):
            Q = np.zeros((N, M))
            for k in range(N):
                act = np.clip(prior[k, i], 0, 1); free = max(0.0, 1 - act.sum())
                q = np.r_[act, free] + 1e-3; q[:Pn] *= (k >= reach[i]); Q[k] = q / q.sum()
            Q = Q ** (1 / temp); al = np.zeros((N, M)); al[0] = Q[0] / Q[0].sum()
            for k in range(1, N): v = (al[k - 1] @ A) * Q[k]; al[k] = v / max(v.sum(), 1e-300)
            seq = np.zeros(N, int); seq[-1] = rng.choice(M, p=al[-1])
            for k in range(N - 2, -1, -1): w = al[k] * A[:, seq[k + 1]]; seq[k] = rng.choice(M, p=w / w.sum())
            cand[:, i] = seq
        key = cand.tobytes()
        if key in seen: continue
        seen.add(key); out.append(cand)
        if len(out) >= K: break
    return out


SPREAD_W = 0.03    # ranking: + SPREAD_W x (last - first) first-contact knot (opposing slots should close together)
LAG_HINGE, LAG_SLIDE = 0.05, 0.005   # servo tracking-lag bounds (rad, m) that set each joint's speed limit
LATE_W = 0.02      # ranking: slack + LATE_W x lift knot (an early-closing grasp leaves time to lift)
SETTLE = 2          # knots between the last planned first contact and the start of object motion
HOVER = 0.02        # approach: on the knot before a slot's first contact, hover this far out along the contact normal


def closing_spread(B, cand):
    Pn = len(B['R']); f = [int(np.argmax(cand[:, i] < Pn)) for i in range(cand.shape[1]) if (cand[:, i] < Pn).any()]
    return (max(f) - min(f)) if f else 0


def joint_speed_limits(S, IKs):
    """per IK joint: speed at which a position servo lags by LAG (quasi-static: qdot = kp / kv x error)."""
    m = S.m; act = {a['jid']: a for a in S.actuators}; v = np.full(len(IKs.joints), np.inf)
    for c, j in enumerate(IKs.joints):
        a = act.get(j)
        if a is None or a['kind'] != 'position' or a['gain'] <= 0: continue
        kv = a['kv'] + float(m.dof_damping[m.jnt_dofadr[j]])
        if kv <= 0: continue
        lag = LAG_SLIDE if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else LAG_HINGE
        v[c] = lag * a['gain'] / kv
    return v


def knot_times(X, vmax, T):
    """transition durations: at least what the fastest-moving joint needs at its speed limit; leftover time spread evenly."""
    need = np.array([np.max(np.abs(X[k + 1] - X[k]) / vmax) for k in range(len(X) - 1)])
    rem = T - need.sum()
    d = need + rem / len(need) if rem > 0 else need * (T / need.sum())
    return np.r_[0.0, np.cumsum(d)], bool(rem >= 0)


def for_sequence(B, cand):
    """copy of B whose rest / k_lift follow this contact sequence: the object moves SETTLE knots after the last slot's first
    contact (the LP's earliest-arrival estimate ignores the time the sampled sequence actually takes to close)."""
    N, Sn = cand.shape; Pn = len(B['R']); firsts = [int(np.argmax(cand[:, i] < Pn)) for i in range(Sn) if (cand[:, i] < Pn).any()]
    kl = min(max(firsts) + SETTLE, N - 3) if firsts else B['k_lift']
    Bc = dict(B); Bc['k_lift'] = kl; Bc['rest'] = [k < kl for k in range(N)]; return Bc


def sample_grasps(B, prior, rng, K=32, temps=(1.0, 2.0), joint=None):
    """whole-grasp sampler: at the held (last) step draw one region per slot from the prior (slots in random order; regions
    incompatible with the slots already placed are excluded; 'free' allowed with its prior mass); all contact slots close
    together at the knot the slowest of them can arrive and keep their region to the end."""
    N, Sn, Pn = prior.shape; ex = {}
    for (i, j), (i2, j2) in B['excl']: ex.setdefault((i, j), set()).add((i2, j2)); ex.setdefault((i2, j2), set()).add((i, j))
    out, seen = [], set()
    for t in range(80 * K):
        temp = temps[t % len(temps)]; asg = {}
        for i in rng.permutation(Sn):
            a = np.clip(prior[-1, i], 0, 1)
            placed = [(i2, j2) for i2, j2 in asg.items() if j2 < Pn]
            if joint is not None and placed:   # conditional on the slots already placed (SA-1 world activities)
                aJ, YJ = joint; c = np.ones(Pn)
                for i2, j2 in placed: c *= np.clip(YJ[i2, j2, i, :], 0, None) / max(aJ[i2, j2], 1e-9)
                a = np.clip(c, 0, 1) * (np.clip(c, 0, 1).sum() <= 1) + (np.clip(c, 0, 1) / max(np.clip(c, 0, 1).sum(), 1e-12)) * (np.clip(c, 0, 1).sum() > 1)
            w = np.r_[a, max(0.0, 1 - a.sum())] + 1e-4
            for j in range(Pn):
                if any((i2, j2) in ex.get((i, j), ()) for i2, j2 in asg.items() if j2 < Pn) or B['reach'][i, j] > N - 2: w[j] = 0
            w = w ** (1 / temp); asg[i] = int(rng.choice(Pn + 1, p=w / w.sum()))
        con = [i for i in range(Sn) if asg[i] < Pn]
        if len(con) < 2: continue
        kc = int(max(B['reach'][i, asg[i]] for i in con)); kc = min(max(kc, 1), N - 4)
        cand = np.full((N, Sn), Pn, int)
        for i in con: cand[kc:, i] = asg[i]
        key = cand.tobytes()
        if key in seen: continue
        seen.add(key); out.append(cand)
        if len(out) >= K: break
    return out


def mode_fixed(B, cand):
    from wrench_lp import wrench_lp
    N, Sn = cand.shape; Pn = len(B['patches']); forbid = np.ones((N, Sn, Pn), bool)
    for k in range(N):
        for i in range(Sn):
            if cand[k, i] < Pn: forbid[k, i, cand[k, i]] = False
    r = wrench_lp(B['patches'], [dict(start=None)] * Sn, B['rest'], B['grav'], B['mu'], N, 1.0, f_ref=L._cap(B),
                  gamma=0.0, rho_e=100., torque=True, forbid=forbid, fmax=L._cap(B), support=B['support'])
    return r, (float(np.sum(r['slack'])) if r['status'] == 'ok' else np.inf)


def object_path(S, B, obj=0, corr=None):
    """(N+1) object poses (pos, R): rest until k_lift, then straight to the goal position, orientation held."""
    o = S.objects[obj]; N = B['N']; p0 = o['start'][:3]; pg = o['goal'][:3]; R0 = quat_mat(o['start'][3:]); out = []
    for k in range(N + 1):
        s = 0.0 if k <= B['k_lift'] else (k - B['k_lift']) / max(N - B['k_lift'], 1)
        out.append((p0 + s * (pg - p0) + (s * np.asarray(corr) if corr is not None else 0.0), R0))
    return out


class IK:
    def __init__(self, S, K_, obj=0):
        m = S.m; self.S = S; self.m = m; self.d = mujoco.MjData(m); self.o = S.objects[obj]
        self.joints = K_.joints; self.qadr = np.array([m.jnt_qposadr[j] for j in self.joints]); self.dadr = np.array([m.jnt_dofadr[j] for j in self.joints])
        self.lo = np.array([S.joint_cmd_range(j)[0] for j in self.joints])
        self.hi = np.array([S.joint_cmd_range(j)[1] for j in self.joints])
        self.q0 = np.array(S.task.x_0[:m.nq], float); self.slots = self.o['slots']; self.rad = {g: K_.radius[g] for g in self.slots}
        # robot geoms that can touch the environment (table): kept out of it
        self.env_pairs = [(g, e) for g in S.robot_geoms for e in S.env_geoms if S.can(g, e)]
        lo_, hi_ = np.where(np.isfinite(self.lo), self.lo, -np.pi), np.where(np.isfinite(self.hi), self.hi, np.pi)
        self.mid = 0.5 * (lo_ + hi_); self.rng = np.maximum(hi_ - lo_, 1e-6)

    def set(self, x, obj_pose):
        q = self.q0.copy(); q[self.qadr] = x; oa = self.o['qadr']
        from scipy.spatial.transform import Rotation
        q[oa:oa + 3] = obj_pose[0]; q[oa + 3:oa + 7] = np.roll(Rotation.from_matrix(obj_pose[1]).as_quat(), 1)
        self.d.qpos[:] = q; mujoco.mj_kinematics(self.m, self.d)

    def solve(self, x_prev, obj_pose, targets, free, reg=0.05, lim=0.003, ref=None):
        """targets: {slot: world core target}; free: slots that must keep CLEAR from the object."""
        from scipy.optimize import least_squares
        m, d = self.m, self.d; og = self.o['geoms']
        def res(x):
            self.set(x, obj_pose); out = []
            for g, tg in targets.items():
                c, _ = slot_core(m, d, g, 9)
                if len(c) > 1:   # closest point of the core segment to the target
                    a, b = c[0], c[-1]; ab = b - a; s = np.clip(np.dot(tg - a, ab) / max(ab @ ab, 1e-12), 0, 1); cp = a + s * ab
                else: cp = c[0]
                out += list(30 * (cp - tg))
            for g in free:
                c, r = slot_core(m, d, g, 5)
                for p in c: out.append(300 * max(0.0, r + CLEAR - min(sdf_world(m, d, e, p) for e in og)))
            for g, e in self.env_pairs:
                c, r = slot_core(m, d, g, 3)
                for p in c: out.append(1000 * max(0.0, r - sdf_world(m, d, e, p)))
            return np.r_[out, reg * (x - (x_prev if ref is None else ref)), lim * (x - self.mid) / self.rng]
        lo = np.where(np.isfinite(self.lo), self.lo, -np.inf); hi = np.where(np.isfinite(self.hi), self.hi, np.inf)
        x0 = np.clip(x_prev, lo + 1e-6, hi - 1e-6)
        sol = least_squares(res, x0, bounds=(lo, hi), max_nfev=300, xtol=1e-10, ftol=1e-12)
        self.set(sol.x, obj_pose); err = 0.0
        self.last_env = max([max(0.0, slot_core(m, d, g, 3)[1] - sdf_world(m, d, e, p)) for g, e in self.env_pairs for p in slot_core(m, d, g, 3)[0]] or [0.0])
        for g, tg in targets.items():
            c, _ = slot_core(m, d, g, 9); err = max(err, float(np.min(np.linalg.norm(c - tg, axis=1)) if len(c) == 1 else 0.0))
            if len(c) > 1:
                a, b = c[0], c[-1]; ab = b - a; s = np.clip(np.dot(tg - a, ab) / max(ab @ ab, 1e-12), 0, 1); err = max(err, float(np.linalg.norm(a + s * ab - tg)))
        return sol.x, err


ILC_PASSES = 2
REF_TOL = 0.05     # refinement: reject a sequence whose scaled constraint violation exceeds this
IK_TOL = 0.003      # A5: reject a sequence whose IK misses a contact target / penetrates the environment by more than this
ALIGN_TOL = 0.05    # contact points: member patches within this of the best force alignment are eligible


def contact_points(B, cand, S, rad, obj=0, r_mf=None):
    """per (k, slot) in contact: a member patch of its region, body frame (p, n). Choice: the patches whose outward normal
    best opposes the contact force the mode-fixed LP plans for that slot (a pinch's near-horizontal forces pick a round
    object's equator, a flat face's centre band); slots sharing a region spread out among those (farthest point)."""
    o = S.objects[obj]; P = o['patches']; Pn = len(B['R']); N, Sn = cand.shape; out = {}
    for k in range(N):
        by = {}
        for i in range(Sn):
            if cand[k, i] < Pn: by.setdefault(cand[k, i], []).append(i)
        for j, sl in by.items():
            mem = B['R'][j]['members']; pts = P['p'][mem]; nrm = P['n'][mem]
            fdir = np.zeros(3)
            if r_mf is not None and r_mf.get('status') == 'ok':
                for i in sl:
                    Rg = B['R'][j]; fdir += -Rg['n'] * r_mf['fn'][k, i, j] + Rg['T'] @ r_mf['ft'][k, i, j]
            if np.linalg.norm(fdir) > 1e-9 and os.environ.get('AUTO_ALIGN', '1') == '1':
                al = nrm @ (-fdir / np.linalg.norm(fdir)); elig = np.nonzero(al >= al.max() - ALIGN_TOL)[0]
            else:
                elig = np.arange(len(mem))
            cen = pts[elig].mean(0); chosen = [int(elig[np.argmin(np.linalg.norm(pts[elig] - cen, axis=1))])]
            while len(chosen) < len(sl):
                dmin = np.min(np.linalg.norm(pts[elig][:, None] - pts[chosen][None], axis=-1), axis=1); chosen.append(int(elig[np.argmax(dmin)]))
            if len(sl) > 1:
                ax = np.linalg.svd(pts[elig] - pts[elig].mean(0) if len(elig) > 1 else pts - pts.mean(0))[2][0]; chosen = sorted(chosen, key=lambda c: pts[c] @ ax)
            for i, c in zip(sorted(sl, key=lambda i: B['slots'][i]), chosen): out[(k, i)] = (P['p'][mem[c]], P['n'][mem[c]])
    return out


def ik_plan(S, K_, B, cand, IKs, r_mf=None, corr=None):
    N, Sn = cand.shape; path = object_path(S, B, corr=corr); o = S.objects[0]; cps = contact_points(B, cand, S, None, r_mf=r_mf)
    x = IKs.q0[IKs.qadr].copy(); X = [x.copy()]; errs = []
    def targets_at(k):
        pos, R = path[k + 1]; tg = {}; free = []
        for i, g in enumerate(B['slots']):
            if (k, i) in cps: p, n = cps[(k, i)]; tg[g] = pos + R @ (p + (IKs.rad[g] - SQ_GEO) * n)
            else: free.append(g)
        return (pos, R), tg, free
    # grasp-first: the full-grasp pose at the lift knot, then approach knots regularized toward it (not chained greedily)
    kg = min(B['k_lift'], N - 1); pose_g, tg_g, fr_g = targets_at(kg); q_grasp, _ = IKs.solve(x, pose_g, tg_g, fr_g)
    for k in range(N):
        pos, R = path[k + 1]; tg = {}; free = []
        for i, g in enumerate(B['slots']):
            if (k, i) in cps:
                p, n = cps[(k, i)]; tg[g] = pos + R @ (p + (IKs.rad[g] - SQ_GEO) * n)
            elif (k + 1, i) in cps:                       # approach: hover out along the normal of the next contact
                p, n = cps[(k + 1, i)]; tg[g] = pos + R @ (p + (IKs.rad[g] + HOVER) * n)
            else: free.append(g)
        x, e = IKs.solve(x, (pos, R), tg, free, ref=(q_grasp if k < kg else None)); X.append(x.copy()); errs.append(max(e, IKs.last_env))
    return np.array(X), np.array(errs), cps, path


# ----------------------------------------------------------------------------------------------------------------- A6
def controls(S, B, IKs, X, cand, r_mf, cps, path, lift_delay=0.0, track_corr=None, gain=1.0, shift=None, forces=None):
    m = S.m; task = S.task; N = B['N']; dt = m.opt.timestep; H = task.horizon; Tk = H * dt / N
    tk = B['tk'] if 'tk' in B else np.arange(N + 1) * Tk; t = np.arange(H) * dt + dt
    # arrival rule: the object-moving part of the timeline starts lift_delay later (knots after k_lift shifted)
    # the object-moving part (after the lift knot) starts lift_delay later and is compressed into the remaining time, so a
    # delayed lift still reaches the goal (shifting it would cut its end off at the horizon)
    tl = tk[B['k_lift']]; Tend = tk[-1]
    tw = np.where(t <= tl, t, np.where(t <= tl + lift_delay, tl, tl + (t - tl - lift_delay) * (Tend - tl) / max(Tend - tl - lift_delay, 1e-6)))
    Q = np.stack([np.interp(tw, tk, X[:, j]) for j in range(X.shape[1])], 1)      # (H, njoints)
    if shift:   # synchronized arrival: joint c's targets advanced by shift[c] seconds (late slots' own chains)
        for c, sh in shift.items():
            if sh: Q[:, c] = np.interp(tw + sh, tk, X[:, c])
    # force feed-forward on contact knots: dq = gain * J^T f / kp per joint (position servos)
    act_of = {a['jid']: a for a in S.actuators}; ff = np.zeros((N + 1, X.shape[1])); o = S.objects[0]
    if (r_mf is not None and r_mf['status'] == 'ok') or forces is not None:
        for k in range(N):
            IKs.set(X[k + 1], path[k + 1])
            for i, g in enumerate(B['slots']):
                if (k, i) not in cps: continue
                j = cand[k, i]; Rg = B['R'][j]; R = path[k + 1][1]
                f = forces[(k, i)] if forces is not None and (k, i) in forces else R @ (-Rg['n'] * r_mf['fn'][k, i, j] + Rg['T'] @ r_mf['ft'][k, i, j])
                p, n = cps[(k, i)]; pw = path[k + 1][0] + R @ p
                mujoco.mj_comPos(m, IKs.d)   # mj_jac needs the com quantities (all zeros after mj_kinematics alone)
                jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, IKs.d, jp, None, pw, m.geom_bodyid[g])
                tau = jp[:, IKs.dadr].T @ f
                for c, jid in enumerate(IKs.joints):
                    a = act_of.get(jid)
                    if a is not None and a['kind'] == 'position' and a['gain'] > 0: ff[k + 1, c] += gain * FF_SCALE * tau[c] / a['gain']
    Q = Q + np.stack([np.interp(tw, tk, ff[:, j]) for j in range(ff.shape[1])], 1)
    if track_corr is not None: Q = Q + track_corr
    off = np.asarray(getattr(task, 'u_offset', np.zeros(m.nu)), float); us = np.zeros((H, m.nu))
    base = np.asarray(task.u_ref, float) + off
    us[:] = base
    for i, a in enumerate(S.actuators):
        if a['jid'] in IKs.joints: us[:, i] = Q[:, IKs.joints.index(a['jid'])]
    us = us - off
    return np.clip(us, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]), Q, tw


def arrivals(S, B, cand, Xs, tol=5e-4):
    """first step each planned-contact slot is within tol of the object (None = never)."""
    m = S.m; d = mujoco.MjData(m); og = S.objects[0]['geoms']; slots = [B['slots'][i] for i in range(cand.shape[1]) if (cand[:, i] < len(B['R'])).any()]
    first = {g: None for g in slots}; ft = np.zeros(6)
    for k in range(0, len(Xs), 2):
        d.qpos[:] = Xs[k, :m.nq]; mujoco.mj_kinematics(m, d)
        for g in slots:
            if first[g] is None and min(mujoco.mj_geomDistance(m, d, g, e, 0.05, ft) for e in og) <= tol: first[g] = k
        if all(v is not None for v in first.values()): break
    return first


def rollout_plan(S, B, IKs, X, cand, r_mf, cps, path, sim, metric, passes=3, max_delay=0.8, step=0.2, forces=None):
    m = S.m; task = S.task; ld = 0.0; corr = None; log = []
    us, Q, tw = controls(S, B, IKs, X, cand, r_mf, cps, path, ld, forces=forces)
    Xs = np.asarray(sim(task, us))
    # shared base joints (ancestors of every slot) are always tracked; other joints only when their slot is free
    chains = {g: {j for j in IKs.joints if _is_anc(m, m.jnt_bodyid[j], m.geom_bodyid[g])} for g in B['slots']}
    shared = set.intersection(*chains.values())
    for p in range(passes):                   # tracking ILC
        qact = Xs[1:, IKs.qadr]; e = Q - qact; dtk = task.horizon * m.opt.timestep / B['N']; tkk = B['tk'] if 'tk' in B else np.arange(B['N'] + 1) * dtk
        for c, jid in enumerate(IKs.joints):
            if jid in shared: continue
            for i, g in enumerate(B['slots']):
                if jid in chains[g]:
                    kk = np.clip(np.searchsorted(tkk, tw, side='right') - 1, 0, B['N'] - 1); mask = cand[kk, i] < len(B['R'])
                    e[mask, c] = 0.0
        corr = e if corr is None else corr + e
        us, Q, tw = controls(S, B, IKs, X, cand, r_mf, cps, path, ld, track_corr=corr, forces=forces); Xs = np.asarray(sim(task, us))
    # synchronized arrival: advance each late slot's own chain (non-shared joints) by its delay behind the earliest slot
    plan_first = {B['slots'][i]: int(np.argmax(cand[:, i] < len(B['R']))) for i in range(cand.shape[1]) if (cand[:, i] < len(B['R'])).any()}
    dtk_ = task.horizon * m.opt.timestep / B['N']; shift = {}; sh_slot = {g: 0.0 for g in plan_first}
    for p in range(int(os.environ.get('AUTO_SYNC', '0')) * 3):
        arr = arrivals(S, B, cand, Xs)
        got = [a for a in arr.values() if a is not None]
        if not got or len(got) == len(arr) and max(got) - min(got) <= 2: break
        ref_t = min(got) * m.opt.timestep
        for g, a in arr.items():
            late = (a * m.opt.timestep - ref_t) if a is not None else max(plan_first[g] * dtk_ + dtk_ - ref_t, 5 * m.opt.timestep)
            if late > 2 * m.opt.timestep: sh_slot[g] += late
        shift = {c: max([sh_slot[g] for g in sh_slot if IKs.joints[c] in chains[g]] or [0.0]) for c, jid in enumerate(IKs.joints) if jid not in shared}
        us, Q, tw = controls(S, B, IKs, X, cand, r_mf, cps, path, ld, track_corr=corr, shift=shift, forces=forces); Xs = np.asarray(sim(task, us))
        log.append(('sync', {m.geom(g).name or int(g): round(v, 2) for g, v in sh_slot.items()}))
    while ld < max_delay - 1e-9:              # arrival rule
        arr = arrivals(S, B, cand, Xs); k_obj = int((B['tk'][B['k_lift']] if 'tk' in B else B['k_lift'] * task.horizon * m.opt.timestep / B['N']) / m.opt.timestep)
        late = [g for g, a in arr.items() if a is None or a > k_obj + int(round(ld / m.opt.timestep))]
        log.append((round(ld, 2), {m.geom(g).name or int(g): a for g, a in arr.items()}))
        if not late: break
        ld += step; us, Q, tw = controls(S, B, IKs, X, cand, r_mf, cps, path, ld, track_corr=corr, shift=shift, forces=forces); Xs = np.asarray(sim(task, us))
    return us, Xs, dict(lift_delay=ld, arrivals=log, shift=shift)


def _is_anc(m, b, child):
    while child != 0:
        if child == b: return True
        child = m.body_parentid[child]
    return b == 0


# --------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task'); ap.add_argument('--K', type=int, default=12); ap.add_argument('--cand', type=int, default=24)
    ap.add_argument('--top', type=int, default=4); ap.add_argument('--label', default='AUTO'); ap.add_argument('--fine', type=int, default=2)
    a = ap.parse_args()
    import xfer_tool  # noqa: F401  (adds the doc script paths)
    import tgate_patch, truestep_patch; tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
    from simtools import sim_true, metric
    nm, _, sd = a.task.partition(':'); seed = int(sd or 0); os.makedirs(RES_DIR, exist_ok=True)
    t0 = time.time(); S = Scene(load_task(nm, seed)); K_ = Kin(S, 3000); B = L.build(S, K_, Kreg=a.K)
    cache = os.path.join(RES_DIR, f'lp_{nm}_{seed}_K{a.K}.npz')
    if os.path.exists(cache): z = np.load(cache); prior = z['a']
    else:
        r = None
        if os.environ.get('LP_SOLVER', 'ipm') == 'ipm':   # GPU block IPM (lp_ipm.py); HiGHS per-stage decomposition as fallback
            try:
                import lp_ipm; r = lp_ipm.solve_decomposed_ipm(B)
                if r.get('status') != 'ok': r = None
            except Exception as e:
                print('LP: GPU IPM unavailable, falling back to HiGHS:', repr(e)[:120], flush=True); r = None
        if r is None: r = L.solve_decomposed(B)
        prior = r['a']; np.savez(cache, a=prior, slack=r['slack'])
    t_lp = time.time() - t0
    reach = B['reach'].min(1) * 0 + 0
    reach = np.array([[B['reach'][i, j] for j in range(len(B['R']))] for i in range(len(B['slots']))])
    first = reach.min(1)
    joint = L.joint_at_stage(B) if os.environ.get('AUTO_JOINT', '1') == '1' else None
    C = (sample_grasps(B, prior, np.random.default_rng(seed), a.cand, joint=joint) if os.environ.get('AUTO_SAMPLER', 'grasp') == 'grasp'
         else sample_sequences(prior, first, np.random.default_rng(seed), a.cand))
    scored = sorted(((mode_fixed(for_sequence(B, c), c), c) for c in C), key=lambda z: z[0][1] + LATE_W * for_sequence(B, z[1])['k_lift'] + SPREAD_W * closing_spread(B, z[1]))
    IKs = IK(S, K_); m = S.m; rows = []; best = None; vmax = joint_speed_limits(S, IKs)
    print('joint speed limits', dict(zip([m.joint(j).name for j in IKs.joints], np.round(vmax, 3))), flush=True)
    import xfer_tool as XT
    nfeas = 0; nrej = 0
    for rank, ((r_mf, sl), cand) in enumerate(scored):
        if nfeas >= a.top: break
        t1 = time.time(); Bc = for_sequence(B, cand); X, errs, cps, path = ik_plan(S, K_, Bc, cand, IKs, r_mf=r_mf)
        if errs.max() > IK_TOL:   # A5 exact check: contact targets missed or environment penetrated -> reject
            nrej += 1; continue
        nfeas += 1
        fws = None; viol = None
        if os.environ.get('AUTO_REFINE', '1') == '1':   # mode-fixed nonlinear refinement (refine.py)
            import refine as RF
            Xr, cps_r, fws, viol = RF.refine_plan(IKs, S, Bc, cand, X, path, B['mu'] * (1 + L.MARGIN), Bc['k_lift'])
            if viol > REF_TOL:   # the grasp cannot hold the object (balance / friction / contact infeasible): reject
                nrej += 1; nfeas -= 1; continue
            X = Xr; cps = {**cps, **cps_r}
        Bc['tk'], fits = knot_times(X, vmax, S.task.horizon * S.m.opt.timestep) if os.environ.get('AUTO_PACE', '1') == '1' else (np.arange(B['N'] + 1) * S.task.horizon * S.m.opt.timestep / B['N'], True)
        us, Xs, info = rollout_plan(S, Bc, IKs, X, cand, r_mf, cps, path, sim_true, metric, forces=fws)
        o_ = S.objects[0]; oa = o_['qadr']; corr = np.zeros(3); fin0 = float(metric(S.task, Xs[-1])); info['ilc'] = 0
        for it in range(ILC_PASSES):   # final-position ILC: shift the object path over the lift by the final error, re-solve IK
            if fin0 < 0.01 or not np.isfinite(Xs[-1]).all(): break
            corr = corr + (o_['goal'][:3] - Xs[-1, oa:oa + 3])
            if np.linalg.norm(corr) > 0.2: break
            X2, e2, cps2, path2 = ik_plan(S, K_, Bc, cand, IKs, r_mf=r_mf, corr=corr)
            if e2.max() > IK_TOL: break
            Bc2 = dict(Bc)
            if os.environ.get('AUTO_PACE', '1') == '1': Bc2['tk'], _ = knot_times(X2, vmax, S.task.horizon * S.m.opt.timestep)
            us2, Xs2, info2 = rollout_plan(S, Bc2, IKs, X2, cand, r_mf, cps2, path2, sim_true, metric)
            f2 = float(metric(S.task, Xs2[-1]))
            if f2 < fin0: us, Xs, info, fin0, X, cps, path, Bc = us2, Xs2, dict(info2, ilc=it + 1), f2, X2, cps2, path2, Bc2
            else: break
        info['knot_times_fit'] = fits
        fin = float(metric(S.task, Xs[-1])); row = dict(label=a.label, task=nm, seed=seed, plan=rank, slack=sl, ik_err_max=float(errs.max()),
                   final=fin, ok=fin < 0.01, refine_viol=viol, lift_delay=info['lift_delay'], ilc=info.get('ilc'), fit=info.get('knot_times_fit'), t=round(time.time() - t1, 1),
                   contacts={m.geom(B['slots'][i]).name or str(B['slots'][i]): [int(v) for v in cand[:, i]] for i in range(cand.shape[1])})
        if row['ok'] and a.fine:
            fname = nm + f'F{a.fine}T'
            import bench_tasks as T
            if fname not in T.TASKS: XT.fine_alg(nm, a.fine)
            Xf = np.asarray(sim_true(T.TASKS[fname](seed), np.repeat(us, a.fine, 0)))[::a.fine]; row['final_fine'] = float(metric(S.task, Xf[-1]))
        row['key'] = (max(row['final'], row.get('final_fine', row['final'])) if row['ok'] else 10 + row['final'])
        print(json.dumps(row), flush=True); rows.append(row)
        if best is None or row['key'] < best[0]['key']: best = (row, us)
    print(f'IK feasibility: {nfeas} feasible, {nrej} rejected of {len(scored)} candidates', flush=True)
    if best is None: print(f'SEED {seed}: no IK-feasible candidate'); return
    np.savez(os.path.join(RES_DIR, f'{a.label}_{nm}_{seed}.npz'), us=best[1])
    with open(os.path.join(RES_DIR, 'rows.jsonl'), 'a') as fh:
        for r_ in rows: fh.write(json.dumps(r_) + '\n')
    b = best[0]; print(f'SEED {seed}: best plan {b["plan"]} final {b["final"]:.4f} fine {b.get("final_fine")} robust {b["ok"] and b.get("final_fine", 9) < 0.01}  (LP {t_lp:.0f} s, total {time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__': main()
