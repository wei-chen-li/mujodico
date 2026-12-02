"""Automatic abstract model (reduced contact model) built from the MuJoCo scene, solved for a fixed contact schedule.

Model (all quantities from the MuJoCo model / task):
  base      deepest common ancestor body of the slot geoms; pose per knot (position, rotation vector w.r.t. its start).
            Range: box over base poses sampled from the joints above it.
  slots     slot cores (sphere centre / capsule centre) as points in the base frame; reach = oriented box (principal axes of
            core positions sampled from the joints below the base); same-body pairs with constant sampled offset -> equality.
  object    rigid body, pose per knot (position, rotation vector); analytic signed distance of its geoms (object frame).
  contacts  scheduled slot: sdf_obj(core) = radius, force in the friction pyramid (margin) about the sdf normal, fn >= FN_MIN mg;
            free slot: sdf_obj >= radius + CLEAR; every slot above the environment (sdf_env >= radius).
  supports  scene support points: sdf_env >= 0, force in the friction pyramid, fn x gap <= COMP (relaxed complementarity).
  balance   quasi-static force + torque about the object's centre of mass, every knot.
  speed     base position / slot (base frame) per knot <= v_max h; objective = task goal cost on the final object position +
            smoothness + small forces. IPOPT via CasADi (symbolic; exact gradients, L-BFGS Hessian).
Output: per knot world positions of every slot core, base pose, object path, world contact forces -> plan.IK / controls.
"""
import numpy as np
import mujoco
import casadi as ca
from scipy.spatial.transform import Rotation
from kin import slot_core

import os as _os0
FN_MIN, MARGIN, CLEAR, COMP = 0.05, 0.3, float(_os0.environ.get('ABS_CLEAR', '0.006')), 1e-4
V_BASE, V_SLOT, V_OBJ, W_OBJ = 0.3, 0.3, 0.3, 3.0   # speed limits (m/s, rad/s): settings
FCAP = _os0.environ.get('ABS_FCAP', '0') == '1'   # contact force <= the slot's actuator-limited capacity (setting under test)
STALL = _os0.environ.get('ABS_STALL', '1') == '1'   # early stop of non-improving infeasible solves (setting; default since 2026-12-02 ~12:40)
STALL_MIN, STALL_WIN, STALL_VIOL = int(_os0.environ.get('ABS_STALL_MIN', '300')), int(_os0.environ.get('ABS_STALL_WIN', '200')), float(_os0.environ.get('ABS_STALL_VIOL', '0.5'))
EXPAND = _os0.environ.get('ABS_EXPAND', '0') == '1'   # CasADi MX -> SX expansion for the trajectory NLP (S1: ~3x faster per iteration; setting under test)
EXPAND_STATIC = False   # S2: expand flipped one static-check decision on cube s40 -> off for static_grasp
RBOUND = _os0.environ.get('ABS_RBOUND', '1') == '1'   # clearance of non-contact slots by the geom bounding radius (setting; default since 2026-12-02 10:10)
BODY_CLEAR = _os0.environ.get('ABS_BODY', '1') == '1'   # clearance of non-slot robot geoms welded to the base (setting)
SWEPT = _os0.environ.get('ABS_SWEPT', '1') == '1'   # swept (between-knot) clearance of non-contact slot segments: setting
STICK, SLIP = float(_os0.environ.get('ABS_STICK', '0.0002')), 1e-6
W_GOAL, W_SMOOTH, W_F = 1e3, 10.0, 1e-3
V_BROT, W_BROT = 1.0, 0.1   # base rotation speed limit (rad/s) and reorientation cost (least effort): settings
G = mujoco.mjtGeom


def _rodrigues(r):
    th = ca.sqrt(ca.sumsqr(r) + 1e-12); k = r / th
    K = ca.vertcat(ca.horzcat(0, -k[2], k[1]), ca.horzcat(k[2], 0, -k[0]), ca.horzcat(-k[1], k[0], 0))
    return ca.MX.eye(3) + ca.sin(th) * K + (1 - ca.cos(th)) * (K @ K)


def _tangents(n):
    a = ca.if_else(ca.fabs(n[0]) < 0.9, ca.DM([1, 0, 0]), ca.DM([0, 1, 0]))
    t1 = ca.cross(n, a); t1 = t1 / ca.sqrt(ca.sumsqr(t1) + 1e-12); return t1, ca.cross(n, t1)


def _sdf_local(t, size, q):
    """analytic signed distance of a primitive at local point q (casadi)."""
    s = size
    if t == int(G.mjGEOM_SPHERE): return ca.norm_2(q) - s[0]
    if t == int(G.mjGEOM_CAPSULE):
        z = ca.fmin(ca.fmax(q[2], -s[1]), s[1]); return ca.norm_2(q - ca.vertcat(0, 0, z)) - s[0]
    if t == int(G.mjGEOM_CYLINDER):
        dr = ca.sqrt(q[0] ** 2 + q[1] ** 2 + 1e-12) - s[0]; dz = ca.fabs(q[2]) - s[1]
        return ca.sqrt(ca.fmax(dr, 0) ** 2 + ca.fmax(dz, 0) ** 2 + 1e-12) + ca.fmin(ca.fmax(dr, dz), 0)
    if t == int(G.mjGEOM_BOX):
        e = ca.fabs(q) - ca.DM(s[:3]); return ca.sqrt(ca.sumsqr(ca.fmax(e, 0)) + 1e-12) + ca.fmin(ca.mmax(e), 0)
    if t == int(G.mjGEOM_PLANE): return q[2]
    raise ValueError(f'geom type {t} has no analytic sdf here')



class _StallStop(ca.Callback):
    """IPOPT iteration callback: stop when the max constraint violation has not halved over the last STALL_WIN iterations
    (after STALL_MIN) while still above STALL_VIOL (problems that never become feasible)."""
    def __init__(self, nx, ng, lbg, ubg):
        ca.Callback.__init__(self); self.nx, self.ng, self.lbg, self.ubg = nx, ng, lbg, ubg; self.hist = []; self.stopped = False
        self.construct('stall_stop', {})
    def get_n_in(self): return ca.nlpsol_n_out()
    def get_n_out(self): return 1
    def get_name_in(self, i): return ca.nlpsol_out(i)
    def get_name_out(self, i): return 'ret'
    def get_sparsity_in(self, i):
        n = ca.nlpsol_out(i)
        if n == 'f': return ca.Sparsity.scalar()
        if n in ('x', 'lam_x'): return ca.Sparsity.dense(self.nx)
        if n in ('g', 'lam_g'): return ca.Sparsity.dense(self.ng)
        return ca.Sparsity(0, 0)
    def eval(self, arg):
        g = np.array(arg[ca.nlpsol_out().index('g')]).ravel()
        v = float(np.max(np.r_[0.0, self.lbg - g, g - self.ubg])); self.hist.append(v); h = self.hist; n = len(h)
        if n >= STALL_MIN and v > STALL_VIOL and min(h[-STALL_WIN:]) > 0.5 * min(h[:-STALL_WIN] or [np.inf]):
            self.stopped = True; return [1]
        return [0]

class AbstractModel:
    def __init__(self, S, K_, nsamp=3000, seed=0):
        m = S.m; self.S, self.m = S, m
        movers = [x for x in S.objects if x['moving']] or S.objects
        o = movers[0]; self.o = o; self.slots = list(o['slots'])
        self.static_objs = [x for x in S.objects if x is not o and not x['moving']]   # planned as static environment (rule)
        d = mujoco.MjData(m); q0 = np.array(S.task.x_0[:m.nq], float)
        # base = deepest common ancestor of the slot bodies
        def chain(b):
            out = []
            while b != 0: out.append(b); b = m.body_parentid[b]
            return out
        chains = [chain(m.geom_bodyid[g]) for g in self.slots]; common = set(chains[0]).intersection(*map(set, chains[1:]))
        self.base = max(common, key=lambda b: len(chain(b)))
        robot_j = [j for j in range(m.njnt) if m.jnt_bodyid[j] in S.robot and m.jnt_type[j] in (2, 3)]
        anc = set(chain(self.base)); self.j_above = [j for j in robot_j if m.jnt_bodyid[j] in anc]
        self.j_below = [j for j in robot_j if j not in self.j_above]
        rng = np.random.default_rng(seed)
        lim = lambda j: (m.jnt_range[j] if m.jnt_limited[j] else np.array([-np.pi, np.pi]))
        d.qpos[:] = q0; mujoco.mj_kinematics(m, d); self.B0p = d.xpos[self.base].copy(); self.B0R = d.xmat[self.base].reshape(3, 3).copy()
        # base pose range (joints above), slot reach in the base frame (joints below)
        bp, br, cores = [], [], {g: [] for g in self.slots}
        for _ in range(nsamp):
            q = q0.copy()
            for j in self.j_above: a, b = lim(j); q[m.jnt_qposadr[j]] = rng.uniform(a, b)
            d.qpos[:] = q; mujoco.mj_kinematics(m, d); bp.append(d.xpos[self.base].copy())
            br.append((Rotation.from_matrix(d.xmat[self.base].reshape(3, 3)) * Rotation.from_matrix(self.B0R).inv()).as_rotvec())
            q = q0.copy()
            for j in self.j_below: a, b = lim(j); q[m.jnt_qposadr[j]] = rng.uniform(a, b)
            d.qpos[:] = q; mujoco.mj_kinematics(m, d); Rb = d.xmat[self.base].reshape(3, 3); pb = d.xpos[self.base]
            for g in self.slots: cores[g].append(Rb.T @ (slot_core(m, d, g)[0].mean(0) - pb))
        bp, br = np.array(bp), np.array(br); self.bp_lo, self.bp_hi = bp.min(0), bp.max(0); self.br_lo, self.br_hi = br.min(0), br.max(0)
        self.reach = {}
        for g in self.slots:
            C = np.array(cores[g]); mu = C.mean(0); U = np.linalg.svd(C - mu, full_matrices=False)[2]; Y = (C - mu) @ U.T
            self.reach[g] = (mu, U, Y.min(0) - 1e-4, Y.max(0) + 1e-4)
        self.rad = {g: slot_core(m, d, g)[1] for g in self.slots}
        self.fcap = None
        if FCAP:   # per-slot actuator-limited force capacity (median over kinematic samples; force_cap.py)
            import force_cap; c_ = force_cap.slot_caps(S, K_, self.slots, 200); self.fcap = {g: c_[g][0] for g in self.slots}
        self.rbound = {g: float(m.geom_rbound[g]) if RBOUND else self.rad[g] for g in self.slots}   # bounding radius (capsule tips reach beyond the core radius)
        # same-body pairs: constant offset -> equality
        self.rigid = []
        for a in range(len(self.slots)):
            for b in range(a + 1, len(self.slots)):
                ga, gb = self.slots[a], self.slots[b]
                if True:   # any pair whose sampled relative offset never varies (rigidly attached)
                    D = np.array(cores[ga]) - np.array(cores[gb])
                    if D.std(0).max() < 1e-4: self.rigid.append((a, b, D.mean(0)))
        d.qpos[:] = q0; mujoco.mj_kinematics(m, d)
        self.c0 = {g: self.B0R.T @ (slot_core(m, d, g)[0].mean(0) - self.B0p) for g in self.slots}
        # non-slot robot collision geoms welded to the base that can touch the object (e.g. a palm): clearance bodies
        bw = m.body_weldid[self.base]
        self.body_pts = [(np.array([self.B0R.T @ (p_ - self.B0p) for p_ in slot_core(m, d, g)[0]]), slot_core(m, d, g)[1])
                         for g in range(m.ngeom) if g not in self.slots and m.geom_bodyid[g] in S.robot and m.body_weldid[m.geom_bodyid[g]] == bw
                         and any(S.can(g, e) for e in o['geoms'])] if BODY_CLEAR else []
        self.obj_geoms = [(int(m.geom_type[g]), np.array(m.geom_size[g]), np.array(m.geom_pos[g]), Rotation.from_quat(np.roll(m.geom_quat[g], -1)).as_matrix())
                          for g in o['geoms'] if any(S.can(s_, g) for s_ in self.slots)]
        env_geoms = list(S.env_geoms) + [g for x in self.static_objs for g in x['geoms'] if any(S.can(g2, g) for g2 in o['geoms'])]
        self.env_geom_ids = env_geoms
        self.env = [(int(m.geom_type[e]), np.array(m.geom_size[e]), np.array(d.geom_xpos[e]), np.array(d.geom_xmat[e]).reshape(3, 3)) for e in env_geoms]
        sp_ = [s_['p'] for s_ in o['supports']]; sel = [0] if sp_ else []
        while sp_ and len(sel) < min(4, len(sp_)):
            dd = np.min(np.linalg.norm(np.array(sp_)[:, None] - np.array(sp_)[sel][None], axis=-1), axis=1); sel.append(int(np.argmax(dd)))
        self.sup = [o['supports'][i] for i in sel]
        self._build_fns()

    def _build_fns(self):
        ps = ca.MX.sym('p', 3); Ps = ca.MX.sym('P', 3); Rs = ca.MX.sym('R', 3, 3)
        so = self._sdf_obj_expr(ps, Ps, Rs); se = self._sdf_env_expr(ps)
        self.f_obj = ca.Function('so', [ps, Ps, Rs], [so, ca.gradient(so, ps)]); self.f_env = ca.Function('se', [ps], [se, ca.gradient(se, ps)])

    def sdf_obj(self, pw, P, R):
        r = self.f_obj(pw, P, R); return r[0], r[1]

    def sdf_env(self, pw):
        r = self.f_env(pw); return r[0], r[1]

    def _sdf_obj_expr(self, pw, P, R):
        """object signed distance at world point pw; object pose (P, R) (casadi)."""
        q = R.T @ (pw - P); out = None
        for t, s, gp, gR in self.obj_geoms:
            v = _sdf_local(t, s, ca.DM(gR).T @ (q - ca.DM(gp)))
            out = v if out is None else ca.fmin(out, v)
        return out

    def _sdf_env_expr(self, pw):
        out = None
        for t, s, ep, eR in self.env:
            v = _sdf_local(t, s, ca.DM(eR).T @ (pw - ca.DM(ep)))
            out = v if out is None else ca.fmin(out, v)
        return out

    def static_grasp(self, assign, nreg, ncos=0.7, max_iter=200):
        """single-knot exact check of a grasp in the abstract model (object at its start pose): assign[i] = True if slot i is
        on its region, nreg[i] = that region's outward normal (object frame). Finds a base pose and slot points with every
        assigned slot touching the object with its contact normal within acos(ncos) of the region normal, reach / rigid /
        clearance / environment satisfied. Returns (ok, base_p, base_rotvec, cores_base (S, 3))."""
        o = self.o; R0o = Rotation.from_quat(np.roll(o['start'][3:], -1)).as_matrix(); P0 = ca.DM(o['start'][:3]); Ro = ca.DM(R0o)
        opti = ca.Opti(); bp = opti.variable(3); br = opti.variable(3); C = [opti.variable(3) for _ in self.slots]
        Rb = _rodrigues(br) @ ca.DM(self.B0R); J = 0
        mg = 9.81 * o['mass']; mu = min(float(self.m.geom_friction[g][0]) for g in o['geoms']) / (1 + MARGIN)
        ftot = ca.DM([0, 0, -mg]); tq = ca.DM.zeros(3); cw = P0 + Ro @ ca.DM(o['com'])   # holdable: forces balance gravity
        opti.subject_to(opti.bounded(self.bp_lo, bp, self.bp_hi)); opti.subject_to(opti.bounded(self.br_lo, br, self.br_hi))
        for i, g in enumerate(self.slots):
            mu_, U, lo, hi = self.reach[g]; opti.subject_to(opti.bounded(lo, ca.DM(U) @ (C[i] - mu_), hi))
            pw = bp + Rb @ C[i]; r = self.rad[g]; opti.subject_to(self.sdf_env(pw)[0] >= r); d_, gd = self.sdf_obj(pw, P0, Ro)
            if assign[i]:
                opti.subject_to(d_ == r); n = gd / ca.sqrt(ca.sumsqr(gd) + 1e-12); opti.subject_to(ca.dot(n, Ro @ ca.DM(nreg[i])) >= ncos)
                f = opti.variable(3); fn = -ca.dot(f, n); t1, t2 = _tangents(n); opti.subject_to(fn >= FN_MIN * mg)
                for tt in (t1, t2): opti.subject_to(opti.bounded(-mu * fn, ca.dot(f, tt), mu * fn))
                ftot = ftot + f; tq = tq + ca.cross(pw - r * n - cw, f); J += 1e-3 * ca.sumsqr(f) / mg ** 2
            else: opti.subject_to(d_ >= r + CLEAR)
            J += ca.sumsqr(C[i] - mu_)
        J += W_BROT * ca.sumsqr(br)
        for a, b, v in self.rigid: opti.subject_to(C[a] - C[b] == v)
        opti.subject_to(ftot / mg == 0); opti.subject_to(tq / (mg * 0.05) == 0)
        opti.minimize(J); opti.set_initial(bp, self.B0p)
        for i, g in enumerate(self.slots): opti.set_initial(C[i], self.reach[g][0])
        opti.solver('ipopt', {'print_time': 0, **({'expand': True} if EXPAND_STATIC else {})}, {'max_iter': max_iter, 'print_level': 0, 'tol': 1e-6, 'constr_viol_tol': 1e-6})
        try: sol = opti.solve(); ok = True
        except RuntimeError: sol = opti.debug; ok = False
        return ok, np.array(sol.value(bp)).ravel(), np.array(sol.value(br)).ravel(), np.array([np.array(sol.value(c)).ravel() for c in C])

    def solve(self, on, T, max_iter=500, verbose=0, pts=None, nrm=None, env=None, grasp0=None, objp0=None, init=None, objR0=None, pt_target=None):
        """env: None (supports by relaxed complementarity) or dict(on=(N, ns) bool, slide=(N, ns) bool): scheduled environment modes."""
        """on: (N, S) contact schedule (knot k+1 <- row k). Returns dict with per-knot world slot cores, forces, object path."""
        S_, m, o = self.S, self.m, self.o; N, Sn = on.shape; h = T / N; mg = 9.81 * o['mass']; mu = min(float(m.geom_friction[g][0]) for g in o['geoms']) / (1 + MARGIN)
        opti = ca.Opti(); self._tags = []; _sub = opti.subject_to; _ng = [0]
        def sub(c):   # row counter instead of opti.ng (which rebuilds and costs ~9 ms per call)
            _sub(c); _ng[0] += int(opti.advanced.canon_expr(c).canon.numel())
            if _os0.environ.get('ABS_TAGCHECK') == '1' and _ng[0] != opti.ng: raise RuntimeError(f'row count {_ng[0]} vs {opti.ng}: type {type(c)} shape {getattr(c, "shape", None)} numel {c.numel()} op {c.op() if hasattr(c, "op") else None} is_eq {c.is_op(ca.OP_EQ) if hasattr(c, "is_op") else None} is_le {c.is_op(ca.OP_LE) if hasattr(c, "is_op") else None}')
        def tag(name, c):
            n0 = _ng[0]; sub(c); self._tags.append((name, n0, _ng[0]))
        p_start = o['start'][:3]; R0o = Rotation.from_quat(np.roll(o['start'][3:], -1)).as_matrix(); com = o['com']
        BP = opti.variable(3, N + 1); BR = opti.variable(3, N + 1); OP = opti.variable(3, N + 1); OR = opti.variable(3, N + 1)
        C = [opti.variable(3, N + 1) for _ in range(Sn)]          # slot cores in the base frame
        F = {(k, i): opti.variable(3) for k in range(N) for i in range(Sn) if on[k, i]}
        eon = None if env is None else np.asarray(env['on'], bool); esl = None if env is None else np.asarray(env['slide'], bool)
        FS = {(k, s_): opti.variable(3) for k in range(N) for s_ in range(len(self.sup)) if eon is None or eon[k, s_]}
        sub(BP[:, 0] == self.B0p); sub(BR[:, 0] == 0); sub(OP[:, 0] == p_start); sub(OR[:, 0] == 0)
        for i, g in enumerate(self.slots): sub(C[i][:, 0] == self.c0[g])
        J = 0
        for k in range(N + 1):
            Rb = _rodrigues(BR[:, k]) @ ca.DM(self.B0R); Ro = _rodrigues(OR[:, k]) @ ca.DM(R0o)
            sub(opti.bounded(self.bp_lo, BP[:, k], self.bp_hi)); sub(opti.bounded(self.br_lo, BR[:, k], self.br_hi))
            for i, g in enumerate(self.slots):
                mu_, U, lo, hi = self.reach[g]; tag('reach', opti.bounded(lo, ca.DM(U) @ (C[i][:, k] - mu_), hi))
            for a, b, v in self.rigid: tag('rigid', C[a][:, k] - C[b][:, k] == v)
            if k == 0: continue
            kk = k - 1; ftot = ca.DM([0, 0, -mg]); tq = ca.DM.zeros(3); cw = OP[:, k] + Ro @ ca.DM(com)
            for i, g in enumerate(self.slots):
                pw = BP[:, k] + Rb @ C[i][:, k]; r = self.rad[g]
                tag('slot-env', self.sdf_env(pw)[0] >= r)
                d_, gd = self.sdf_obj(pw, OP[:, k], Ro)
                if on[kk, i]:
                    tag('contact', d_ == r)
                    n = gd / ca.sqrt(ca.sumsqr(gd) + 1e-12)
                    f = F[(kk, i)]; fn = -ca.dot(f, n); t1, t2 = _tangents(n)
                    tag('fn_min', fn >= FN_MIN * mg)
                    if self.fcap is not None and np.isfinite(self.fcap[g]): tag('force cap', ca.sumsqr(f) <= self.fcap[g] ** 2)
                    for tt in (t1, t2): sub(opti.bounded(-mu * fn, ca.dot(f, tt), mu * fn))
                    ftot = ftot + f; tq = tq + ca.cross(pw - r * n - cw, f); J += W_F * ca.sumsqr(f) / mg ** 2
                    if pt_target is not None and pt_target['on'][i]:   # S9 hook (default off): soft target for the slot core in the object frame
                        J += pt_target['w'] * ca.sumsqr(Ro.T @ (pw - OP[:, k]) - ca.DM(pt_target['q'][i]))
                else:
                    tag('clear', d_ >= max(r + CLEAR, self.rbound[g]))
                if SWEPT and not (on[kk, i] and kk >= 1 and on[kk - 1, i]):   # swept clearance: no penetration along the segment
                    Rbp = _rodrigues(BR[:, k - 1]) @ ca.DM(self.B0R); pw0 = BP[:, k - 1] + Rbp @ C[i][:, k - 1]
                    for s_w in (0.25, 0.5, 0.75):
                        dm, _ = self.sdf_obj((1 - s_w) * pw0 + s_w * pw, (1 - s_w) * OP[:, k - 1] + s_w * OP[:, k], Ro)
                        tag('swept', dm >= (self.rbound[g] if not on[kk, i] and not (kk >= 1 and on[kk - 1, i]) else r))   # free segments: whole slot clear
            for pts_b, rb_ in self.body_pts:
                for p_ in pts_b: tag('body clear', self.sdf_obj(BP[:, k] + Rb @ ca.DM(p_), OP[:, k], Ro)[0] >= rb_)
            for s_, sp in enumerate(self.sup):
                pw = OP[:, k] + Ro @ ca.DM(sp['p']); gap, ge = self.sdf_env(pw); ne = ge / ca.sqrt(ca.sumsqr(ge) + 1e-12)
                if eon is not None and not eon[kk, s_]:
                    tag('env clear', gap >= 0); continue                               # scheduled off: no force
                fs = FS[(kk, s_)]; fn = ca.dot(fs, ne); mus = sp['mu'] / (1 + MARGIN); u1, u2 = _tangents(ne)
                if eon is not None: tag('env contact', gap == 0)                        # scheduled on
                else: tag('support gap', gap >= 0); tag('support comp', fn * gap <= COMP * mg)
                sub(fn >= 0); sub(opti.bounded(-mus * fn, ca.dot(fs, u1), mus * fn)); sub(opti.bounded(-mus * fn, ca.dot(fs, u2), mus * fn))
                ftot = ftot + fs; tq = tq + ca.cross(pw - cw, fs)
            # object continuity: speed limits; supports carrying force do not slip; contacts stick on the object
            tag('speed obj', opti.bounded(-V_OBJ * h, OP[:, k] - OP[:, k - 1], V_OBJ * h)); tag('speed obj rot', opti.bounded(-W_OBJ * h, OR[:, k] - OR[:, k - 1], W_OBJ * h))
            Ro_prev = _rodrigues(OR[:, k - 1]) @ ca.DM(R0o)
            for s_, sp in enumerate(self.sup):
                d_sp = (OP[:, k] + Ro @ ca.DM(sp['p'])) - (OP[:, k - 1] + Ro_prev @ ca.DM(sp['p']))
                if eon is None:
                    tag('support no-slip', FS[(kk, s_)][2] * (d_sp[0] ** 2 + d_sp[1] ** 2) <= SLIP * mg); continue
                if not eon[kk, s_] or (kk >= 1 and not eon[kk - 1, s_]): continue       # making contact: no continuity row
                if esl[kk, s_]: tag('env slide', ca.dot(FS[(kk, s_)], d_sp) <= 0)       # friction opposes the slip
                else: tag('env stick', opti.bounded(-STICK, d_sp, STICK))
            if kk >= 1:
                Rb_prev = _rodrigues(BR[:, k - 1]) @ ca.DM(self.B0R)
                for i, g in enumerate(self.slots):
                    if on[kk, i] and on[kk - 1, i]:
                        pw = BP[:, k] + Rb @ C[i][:, k]; pw0 = BP[:, k - 1] + Rb_prev @ C[i][:, k - 1]
                        q1 = Ro.T @ (pw - OP[:, k]); q0 = Ro_prev.T @ (pw0 - OP[:, k - 1])
                        tag('contact stick', opti.bounded(-STICK, q1 - q0, STICK))
            tag('balance F', ftot / mg == 0); tag('balance T', tq / (mg * 0.05) == 0)
            tag('speed base', opti.bounded(-V_BASE * h, BP[:, k] - BP[:, k - 1], V_BASE * h))
            tag('speed base rot', opti.bounded(-V_BROT * h, BR[:, k] - BR[:, k - 1], V_BROT * h)); J += W_BROT * ca.sumsqr(BR[:, k])
            for i in range(Sn): sub(opti.bounded(-V_SLOT * h, C[i][:, k] - C[i][:, k - 1], V_SLOT * h))
            if k >= 2:
                J += W_SMOOTH * (ca.sumsqr(BP[:, k] - 2 * BP[:, k - 1] + BP[:, k - 2]) + ca.sumsqr(BR[:, k] - 2 * BR[:, k - 1] + BR[:, k - 2]) + sum(ca.sumsqr(C[i][:, k] - 2 * C[i][:, k - 1] + C[i][:, k - 2]) for i in range(Sn)))
        # goal: position, plus orientation only if the task's cost weights the object's orientation rows
        Qd = np.diag(np.asarray(S_.task.Q)) if np.ndim(S_.task.Q) == 2 else np.asarray(S_.task.Q); qa = o['qadr']
        r_goal = (Rotation.from_quat(np.roll(o['goal'][3:], -1)) * Rotation.from_matrix(R0o).inv()).as_rotvec()
        w_rot = W_GOAL * 0.01 if Qd[qa + 3:qa + 7].max() > 0 else 0.0
        J += W_GOAL * ca.sumsqr(OP[:, N] - o['goal'][:3]) + w_rot * ca.sumsqr(OR[:, N] - r_goal) + 1e-3 * ca.sumsqr(OR[:, N])
        opti.minimize(J)
        # initial guess: object rests until 2 knots after the first contact, then rises linearly; base and slots from a rigid
        # (Kabsch) fit of the slots' reach centres onto the intended contact targets (contact point + radius x normal)
        k1 = int(np.argmax(on.any(1))) + 1; kl = min(k1 + 2, N)
        if eon is not None and (~eon.any(1)).any(): kl = int(np.argmax(~eon.any(1))) + 1   # object starts moving when all supports are off
        objp = [p_start + max(0.0, (k - kl) / max(N - kl, 1)) * (o['goal'][:3] - p_start) for k in range(N + 1)]
        if objp0 is not None: objp = [np.asarray(v, float) for v in objp0]
        Bg = None
        if grasp0 is not None:   # static grasp solution: base pose (world, object at start) + slot points in the base frame
            Rg = Rotation.from_rotvec(grasp0[1]).as_matrix() @ self.B0R; Bg = (Rg @ np.linalg.inv(self.B0R) @ self.B0R, grasp0[0] - Rg @ np.zeros(3))
            Bg = (Rg, grasp0[0]); self._g0cores = grasp0[2]
        elif pts is not None:
            con = [i for i in range(Sn) if on[:, i].any() and np.linalg.norm(nrm[i]) > 0]
            if len(con) >= 2:
                A_ = np.array([self.reach[self.slots[i]][0] for i in con]); W_ = np.array([R0o @ (pts[i] + self.rad[self.slots[i]] * nrm[i]) for i in con])
                ca_, cw_ = A_.mean(0), W_.mean(0); H = (A_ - ca_).T @ (W_ - cw_); U_, _, Vt = np.linalg.svd(H); Dg = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U_.T))])
                Rg = Vt.T @ Dg @ U_.T; Bg = (Rg, cw_ - Rg @ ca_)        # world = Rg @ base_point + t (object at its start)
        for k in range(N + 1):
            opti.set_initial(OP[:, k], objp[k])
            if Bg is None:
                opti.set_initial(BP[:, k], self.B0p)
                for i, g in enumerate(self.slots): opti.set_initial(C[i][:, k], self.c0[g])
                continue
            a_ = min(1.0, k / max(k1, 1)); Rk = Rotation.from_matrix(self.B0R).inv() * Rotation.from_matrix(Bg[0])   # base start -> grasp
            Rbk = (Rotation.from_rotvec(a_ * Rk.as_rotvec()) * Rotation.from_matrix(self.B0R)).as_matrix()
            tk_ = (1 - a_) * self.B0p + a_ * (Bg[1] + (objp[k] - p_start))
            if objR0 is not None and k >= k1:   # the grasp turns rigidly with the object along the nominal path (rotation of the object about its position)
                Rrel = Rotation.from_matrix(np.asarray(objR0[k]) @ R0o.T); Rb_ = Rrel * Rotation.from_matrix(Bg[0])
                tk_ = objp[k] + Rrel.apply(Bg[1] - p_start); Rk = Rotation.from_matrix(self.B0R).inv() * Rb_
                opti.set_initial(OR[:, k], Rrel.as_rotvec()); Rbk = Rb_.as_matrix()
                opti.set_initial(BP[:, k], tk_); opti.set_initial(BR[:, k], (Rb_ * Rotation.from_matrix(self.B0R).inv()).as_rotvec())   # Rb = rodrigues(BR) @ B0R
            else:
                opti.set_initial(BP[:, k], tk_); opti.set_initial(BR[:, k], a_ * Rk.as_rotvec() if True else 0)
                if objR0 is not None: opti.set_initial(OR[:, k], Rotation.from_matrix(np.asarray(objR0[k]) @ R0o.T).as_rotvec())
            for i, g in enumerate(self.slots):
                if grasp0 is not None:
                    cb = (1 - a_) * self.c0[g] + a_ * self._g0cores[i]
                elif k >= k1 and on[min(k - 1, N - 1), i] and np.linalg.norm(nrm[i]) > 0:
                    w = R0o @ (pts[i] + self.rad[g] * nrm[i]) + (objp[k] - p_start); cb = Rbk.T @ (w - tk_)
                else: cb = self.reach[g][0] if k >= k1 else self.c0[g]
                opti.set_initial(C[i][:, k], cb)
        for (k, s_), v in FS.items(): opti.set_initial(v, [0, 0, mg / max(len(self.sup), 1)])   # (only scheduled-on supports have variables)
        if init is not None and 'BP' in init:   # S1 hook: full warm start, dict(BP, BR, OP, OR (N+1, 3), C (N+1, S, 3), F (N, S, 3), FS (N, ns, 3), ipopt={options}, casadi={plugin options})
            for X_, key_ in ((BP, 'BP'), (BR, 'BR'), (OP, 'OP'), (OR, 'OR')): opti.set_initial(X_, np.asarray(init[key_]).T)
            for i in range(Sn): opti.set_initial(C[i], np.asarray(init['C'])[:, i].T)
            for (k, i), v in F.items(): opti.set_initial(v, np.asarray(init['F'])[k, i])
            for (k, s_), v in FS.items(): opti.set_initial(v, np.asarray(init['FS'])[k, s_])
        import os as _os
        hess = {} if _os.environ.get('ABS_HESS', 'exact') == 'exact' else {'hessian_approximation': 'limited-memory'}
        opti.solver('ipopt', {'print_time': 0, **({'expand': True} if EXPAND else {}), **((init or {}).get('casadi') or {})}, {'max_iter': max_iter, 'print_level': verbose, **hess,
                                                  'tol': 1e-5, 'constr_viol_tol': 1e-5, 'mu_strategy': 'adaptive', **((init or {}).get('ipopt') or {})})
        assert _ng[0] == opti.ng, ('row counter', _ng[0], opti.ng)
        if STALL:   # early stop for problems that never become feasible (re-declares the solver with the callback)
            lbg_ = np.array(ca.evalf(opti.lbg)).ravel(); ubg_ = np.array(ca.evalf(opti.ubg)).ravel(); self._stall = _StallStop(opti.nx, opti.ng, lbg_, ubg_)
            opti.solver('ipopt', {'print_time': 0, 'iteration_callback': self._stall, **({'expand': True} if EXPAND else {}), **((init or {}).get('casadi') or {})},
                        {'max_iter': max_iter, 'print_level': verbose, **hess, 'tol': 1e-5, 'constr_viol_tol': 1e-5, 'mu_strategy': 'adaptive', **((init or {}).get('ipopt') or {})})
        try: sol = opti.solve(); ok = True
        except RuntimeError: sol = opti.debug; ok = False
        out = dict(ok=ok, status=opti.stats()['return_status'], iters=opti.stats()['iter_count'])
        gv = np.array(sol.value(opti.g)).ravel(); lbg = np.array(sol.value(opti.lbg)).ravel(); ubg = np.array(sol.value(opti.ubg)).ravel()
        viol = np.maximum(lbg - gv, 0) + np.maximum(gv - ubg, 0); worst = {}
        for name, a, b in self._tags:
            if b > a: worst[name] = max(worst.get(name, 0.0), float(viol[a:b].max()))
        out['viol_by_group'] = {k: round(v, 5) for k, v in worst.items()}
        BPv, BRv, OPv, ORv = [np.array(sol.value(x)) for x in (BP, BR, OP, OR)]
        cores = np.zeros((N + 1, Sn, 3)); Rbs = []
        for k in range(N + 1):
            Rb = Rotation.from_rotvec(BRv[:, k]).as_matrix() @ self.B0R; Rbs.append(Rb)
            for i in range(Sn): cores[k, i] = BPv[:, k] + Rb @ np.array(sol.value(C[i][:, k])).ravel()
        out.update(base_rv=BRv.T, base_p=BPv.T, base_R=np.array(Rbs), obj_p=OPv.T, obj_R=np.array([Rotation.from_rotvec(ORv[:, k]).as_matrix() @ R0o for k in range(N + 1)]),
                   cores=cores, forces={key: np.array(sol.value(v)).ravel() for key, v in F.items()})
        return out
